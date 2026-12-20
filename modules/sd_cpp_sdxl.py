"""SDXL DGL generation shared by Image Prompt and the optional CUDA CFG test."""
import json

from modules.sd_cpp import SAMPLERS, SCHEDULERS, custom_sigmas


def literal(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def unet_loader(req, path):
    attention = req.diffusion_attention
    options = f', attn_type = {literal(attention)}' if attention else ''
    return f'load_unet({literal(path.resolve().as_posix())}{options})'


def text_lines(req):
    model = literal(req.checkpoint.resolve().as_posix())
    unet = unet_loader(req, req.checkpoint)
    prompt_args = f'width = {req.width}, height = {req.height}, clip_skip = {req.clip_skip}'
    lines = []
    if req.loras:
        paths = literal([path.as_posix() for path, _ in req.loras])
        weights = literal([float(weight) for _, weight in req.loras])
        lines.extend([f'loras = load_loras({paths})',
                      f'text = apply_loras(load_text_encoder({model}), loras, weights = {weights}, require_match = false)',
                      f'unet = apply_loras({unet}, loras, weights = {weights}, require_match = false)'])
    else:
        lines.extend([f'text = load_text_encoder({model})', f'unet = {unet}'])
    lines.extend([f'pos0 = encode_prompt(text, {literal(req.prompt)}, {prompt_args})',
                  f'neg0 = encode_prompt(text, {literal(req.negative)}, {prompt_args})'])
    return lines


def refiner_program(req, preview):
    # Both full SDXL UNets use the base CLIP conditioning and VAE, like Classic.
    lines = ['# version: 0.0.0', 'fn main() {', *text_lines(req)]
    loader = unet_loader(req, req.xl_refiner)
    if req.loras:
        weights = literal([float(weight) for _, weight in req.loras])
        loader = f'apply_loras({loader}, loras, weights = {weights}, require_match = false)'
    lines.append(f'refiner = {loader}')
    lines += sampling_lines(req, 0, preview, tiled=req.vae_tiling, switch=req.xl_switch)
    return '\n'.join(lines) + '\n'


def sampling_lines(req, count, preview, *, tiled, switch=None, control=None):
    vae = literal((req.vae or req.checkpoint).resolve().as_posix())
    dims = f'width = {req.width}, height = {req.height}'
    tiles = ', tiling = tiling()' if tiled else ''
    observer = ', observer = preview()' if preview else ''
    eta = ', eta = 0.3' if req.sampler == 'tcd' else ''
    noise = ', extra_args = "brownian_tree_rng=cuda"' if req.sampler == 'dpmpp_2m_sde_gpu' else ''
    schedule_steps, _ = req.schedule()
    levels = custom_sigmas(req.scheduler, schedule_steps, req.sampler)
    schedule = (f'tensor::vector({literal(levels)}, dtype = "f32")' if levels is not None else
                f'make_sigmas(guided, latent = base, scheduler = "{SCHEDULERS[req.scheduler]}", steps = {schedule_steps})')
    # Build the sigma schedule from a single predictor even for a joint run.
    predictor = 'guided'
    positive, negative = control or (f'pos{count}', f'neg{count}')
    lines = [f'guided = cfg(predictor(unet, {positive}), predictor(unet, {negative}), scale = {req.cfg})']
    if switch is not None:
        lines.extend([
            f'late = cfg(predictor(refiner, pos{count}), predictor(refiner, neg{count}), scale = {req.cfg})',
            f'joint = switch_predictor(guided, late, after_steps = {switch})'])
        predictor = 'joint'
    vae_options = '' if req.sd1 else ', conv_scale = 0.03125'
    lines.append(f'vae = load_vae({vae}{vae_options})')
    mask_options = ''
    if req.mask is None:
        lines.extend([f'base = tensor::zeros(latent_shape(vae, {dims}))', f'sigmas = {schedule}'])
    else:
        lines.extend([
            f'encode_rng = make_rng("cuda", seed = {req.seed})',
            'source = image::to_f32(image::load("init.png"))',
            f'base = vae_to_unet_latents(vae, vae_encode(vae, source, rng = encode_rng{tiles}))',
            'mask = tensor::threshold(image::to_f32(tensor::grayscale(image::load("mask.png"), axis = 0)), threshold = 0.5)',
            'mask_latent = tensor::max_pool2d(mask, kernel = [8, 8], stride = [8, 8])',
            'denoise_mask = tensor::max_pool2d(mask_latent, kernel = [3, 3], padding_before = [1, 1], padding_after = [1, 1])',
            f'full_sigmas = {schedule}',
            f'sigmas = full_sigmas[tensor::numel(full_sigmas) - {req.steps + 1}:]',
        ])
        mask_options = ', base = base, denoise_mask = denoise_mask'
    return lines + [
        f'rng = make_rng("cuda", seed = {req.seed})',
        'start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])',
        f'latent = sample(start, sigmas, predict = {predictor}, method = "{SAMPLERS[req.sampler]}", rng = rng{eta}{noise}{observer}{mask_options})',
        f'pixels = vae_decode(vae, unet_to_vae_latents(vae, latent){tiles})',
        'saved = image::save("image.png", pixels)',
        'return {output_path = saved}', '}'
    ]


# CONDCrossAttn.can_concat permits at most four copies of either sequence.
# DGL cannot branch on runtime shapes. Test only coprime pairs of multipliers
# so at most one pair matches, and the shared length is the least common
# multiple. For 154 vs 231 tokens the multipliers are 3 and 2, respectively.
MATCH_TOKENS = """fn same_length(a, b) {
    delta = a - b
    return 1 - math::min(1, delta * delta)
}
fn match_tokens(cond, target) {
    dims = tensor::shape(cond.crossattn)
    n = dims[1]
    twice = same_length(2*n, target) + same_length(2*n, 3*target)
    thrice = same_length(3*n, target) + same_length(3*n, 2*target) + same_length(3*n, 4*target)
    four = same_length(4*n, target) + same_length(4*n, 3*target)
    copies = 1 + twice + 2*thrice + 3*four
    blocks = tensor::broadcast_to(cond.crossattn, [dims[0], n, copies])
    tokens = tensor::reshape(blocks, [dims[0], n * copies, 1])
    return {crossattn = tokens, vector = cond.vector}
}"""


def batch_program(req, preview):
    lines = ['# version: 0.0.0', MATCH_TOKENS, 'fn main() {', *text_lines(req)]
    lines.extend([
        'p = tensor::shape(pos0.crossattn)[1]',
        'n = tensor::shape(neg0.crossattn)[1]',
        'pos1 = match_tokens(pos0, n)',
        'neg1 = match_tokens(neg0, p)',
        'lengths = tensor::vector([p, n, tensor::shape(pos1.crossattn)[1], tensor::shape(neg1.crossattn)[1]], dtype = "i64")',
        'tensor::save("cfg-lengths.npy", lengths)',
    ])
    lines += sampling_lines(req, 1, preview, tiled=False)
    return '\n'.join(lines) + '\n'
