import gradio as gr
import random
import os
import json
import time
from http.client import HTTPException
import shared
import modules.config
import fooocus_version
import modules.html
import modules.async_worker as worker
import modules.constants as constants
import modules.flags as flags
import modules.config_persistence as config_persistence
import modules.external_api as external_api
import modules.gradio_hijack as grh
import modules.model_families as model_families
from modules import sd_cpp, sd_cpp_split
import modules.sd_cpp_lora_convert as sd_cpp_lora_convert
import modules.style_sorter as style_sorter
import modules.meta_parser
from modules.composition import EMPTY_COMPOSITION
from modules.composition_ui import COMPOSITION_HTML, COMPOSITION_CANVAS_HTML
import args_manager
import copy
import launch

from modules.sdxl_styles import legal_style_names
from modules.private_logger import get_current_html_path
from modules.ui_gradio_extensions import reload_javascript
from modules.auth import auth_enabled, check_auth
from modules.util import is_json

def get_task(*args):
    args = list(args)
    args.pop(0)

    return worker.AsyncTask(args=args)


def backend_sampling(backend, sampler, scheduler):
    samplers, schedulers = flags.sampler_list, flags.scheduler_list
    if backend in (sd_cpp.SD_CPP, *sd_cpp.SPLIT_BACKENDS):
        samplers, schedulers = list(sd_cpp.SAMPLERS), list(sd_cpp.SCHEDULERS)
    elif backend == sd_cpp.COMPARE:
        samplers = [s for s in samplers if s in sd_cpp.SAMPLERS]
        schedulers = [s for s in schedulers if s in sd_cpp.SCHEDULERS]
    method = sampler if sampler in samplers else flags.factory_default_sampler
    schedule = scheduler if scheduler in schedulers else flags.factory_default_scheduler
    return samplers, schedulers, method, schedule


class FooocusBlocks(gr.Blocks):
    def preprocess_data(self, fn_index, inputs, state):
        # A tab opened before the tiled VAE update sends one fewer field.
        # Gradio validates length and preprocesses by position before get_task runs.
        if self.fns[fn_index].fn is get_task:
            expected = self.dependencies[fn_index]['inputs']
            if len(inputs) != len(expected):
                if args_manager.args.sd_cpp and len(inputs) == len(expected) - 1:
                    slot = expected.index(cpp_tiled_vae._id)
                    # Check the old boundary: renderer, UCache, Enhance enabled, mask prompt.
                    if (inputs[slot - 2] in (sd_cpp.NATIVE, sd_cpp.SD_CPP, sd_cpp.COMPARE, sd_cpp.ADVANCED)
                            and isinstance(inputs[slot - 1], bool) and isinstance(inputs[slot], bool)
                            and isinstance(inputs[slot + 1], str) and isinstance(inputs[-1], str)):
                        inputs = [*inputs[:slot], False, *inputs[slot:]]
                        if inputs[slot - 2] == sd_cpp.COMPARE:
                            inputs[slot - 1] = False  # UCache was hidden in this version of Compare.
                        gr.Warning('Older Fooocus tab detected. Tiled VAE is off. Refresh to load the new controls.')
                if len(inputs) != len(expected):
                    # Gradio's default length error prints every submitted value, including prompts and API keys.
                    raise gr.Error('Fooocus controls changed. Refresh this tab before generating again.')
        return super().preprocess_data(fn_index, inputs, state)


def generate_clicked(task: worker.AsyncTask):
    # outputs=[progress_html, progress_window, progress_gallery, gallery]

    if len(task.args) == 0:
        return

    execution_start_time = time.perf_counter()
    finished = False

    yield gr.update(visible=True, value=modules.html.make_progress_html(1, 'Waiting for task to start ...')), \
        gr.update(visible=True, value=None), \
        gr.update(visible=False, value=None), \
        gr.update(visible=False)

    worker.async_tasks.submit(task)

    keep_frames = task.renderer in (sd_cpp.SD_CPP, *sd_cpp.SPLIT_BACKENDS)
    while not finished:
        flag, product = task.yields.take(keep_frames)
        if flag in ('error', 'warning'):
            gr.Warning(product)
        if flag == 'preview':
            percentage, title, image = product
            if hasattr(task, 'comparison_times'):
                second = bool(task.comparison_times)
                percentage = int(percentage / 2) + (50 if second else 0)
                title = ('2/2 · sd-cli · ' if second else '1/2 · Fooocus · ') + title
            yield gr.update(visible=True, value=modules.html.make_progress_html(percentage, title)), \
                gr.update(visible=True, value=image) if image is not None else gr.update(), \
                gr.update(), \
                gr.update(visible=False)
        if flag == 'results':
            yield gr.update(visible=True), \
                gr.update(visible=True), \
                gr.update(visible=True, value=product), \
                gr.update(visible=False)
        if flag == 'finish':
            # The gallery owns the result now. Avoid retaining a second reference
            # to large grids and debug images in the session's currentTask.
            task.results = []
            if not args_manager.args.disable_enhance_output_sorting:
                product = sort_enhance_images(product, task)

            gallery_items = product
            if getattr(task, 'comparison_times', None):
                captions = [f'{name} · {seconds:.2f} s' for name, seconds in task.comparison_times]
                gallery_items = [(image, captions[i] if i < len(captions) else 'Grid')
                                 for i, image in enumerate(product)]
            yield gr.update(visible=False), \
                gr.update(visible=False), \
                gr.update(visible=False), \
                gr.update(visible=True, value=gallery_items)
            finished = True

            # delete Fooocus temp images, only keep gradio temp images
            if args_manager.args.disable_image_log:
                for filepath in product:
                    if isinstance(filepath, str) and os.path.exists(filepath):
                        os.remove(filepath)

    execution_time = time.perf_counter() - execution_start_time
    print(f'Total time: {execution_time:.2f} seconds')
    return


def sort_enhance_images(images, task):
    if not task.should_enhance or len(images) <= task.images_to_enhance_count:
        return images

    sorted_images = []
    walk_index = task.images_to_enhance_count

    for index, enhanced_img in enumerate(images[:task.images_to_enhance_count]):
        sorted_images.append(enhanced_img)
        if index not in task.enhance_stats:
            continue
        target_index = walk_index + task.enhance_stats[index]
        sorted_images.extend(images[walk_index:target_index])
        walk_index += task.enhance_stats[index]

    sorted_images.extend(images[walk_index:])  # The optional image grid follows the per-image results.
    return sorted_images


def inpaint_mode_change(mode, inpaint_engine_version):
    assert mode in modules.flags.inpaint_options

    # inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts,
    # inpaint_disable_initial_latent, inpaint_engine,
    # inpaint_strength, inpaint_respective_field

    if mode == modules.flags.inpaint_option_detail:
        return [
            gr.update(visible=True), gr.update(visible=False, value=[]),
            gr.Dataset.update(visible=True, samples=modules.config.example_inpaint_prompts),
            False, 'None', 0.5, 0.0
        ]

    if inpaint_engine_version == 'empty':
        inpaint_engine_version = modules.config.default_inpaint_engine_version

    if mode == modules.flags.inpaint_option_modify:
        return [
            gr.update(visible=True), gr.update(visible=False, value=[]),
            gr.Dataset.update(visible=False, samples=modules.config.example_inpaint_prompts),
            True, inpaint_engine_version, 1.0, 0.0
        ]

    return [
        gr.update(visible=False, value=''), gr.update(visible=True),
        gr.Dataset.update(visible=False, samples=modules.config.example_inpaint_prompts),
        False, inpaint_engine_version, 1.0, 0.618
    ]


reload_javascript()

title = fooocus_version.full_version

if isinstance(args_manager.args.preset, str):
    title += ' ' + args_manager.args.preset

shared.gradio_root = FooocusBlocks(title=title).queue()

with shared.gradio_root:
    currentTask = gr.State(worker.AsyncTask(args=[]))
    inpaint_engine_state = gr.State('empty')
    with gr.Row():
        with gr.Column(scale=2):
            with gr.Group(elem_id='image_output_area'):
                with gr.Row():
                    progress_window = grh.Image(label='Preview', fast_preview=True, show_label=True, visible=False, height=768,
                                                elem_classes=['main_view'])
                    progress_gallery = gr.Gallery(label='Finished Images', show_label=True, object_fit='contain',
                                                  height=768, visible=False, elem_classes=['main_view', 'image_gallery'])
                progress_html = gr.HTML(value=modules.html.make_progress_html(32, 'Progress 32%'), visible=False,
                                        elem_id='progress-bar', elem_classes='progress-bar')
                gallery = gr.Gallery(label='Gallery', show_label=False, object_fit='contain', visible=True, height=768,
                                     elem_classes=['resizable_area', 'main_view', 'final_gallery', 'image_gallery'],
                                     elem_id='final_gallery')
                gr.HTML(COMPOSITION_CANVAS_HTML, elem_id='composition_surface')
            with gr.Row():
                with gr.Column(scale=17):
                    prompt = gr.Textbox(show_label=False, placeholder="Type prompt here or paste parameters.", elem_id='positive_prompt',
                                        autofocus=True, lines=3)

                    default_prompt = modules.config.default_prompt
                    if isinstance(default_prompt, str) and default_prompt != '':
                        shared.gradio_root.load(lambda: default_prompt, outputs=prompt)

                with gr.Column(scale=3, min_width=0):
                    generate_button = gr.Button(label="Generate", value="Generate", elem_classes='type_row', elem_id='generate_button', visible=True)
                    reset_button = gr.Button(label="Reconnect", value="Reconnect", elem_classes='type_row', elem_id='reset_button', visible=False)
                    load_parameter_button = gr.Button(label="Load Parameters", value="Load Parameters", elem_classes='type_row', elem_id='load_parameter_button', visible=False)
                    skip_button = gr.Button(label="Skip", value="Skip", elem_classes='type_row_half', elem_id='skip_button', visible=False)
                    stop_button = gr.Button(label="Stop", value="Stop", elem_classes='type_row_half', elem_id='stop_button', visible=False)

                    def stop_clicked(currentTask):
                        import ldm_patched.modules.model_management as model_management
                        with model_management.interrupt_processing_mutex:
                            currentTask.last_stop = 'stop'
                            worker.async_tasks.cancel_pending(currentTask)
                            if currentTask.processing:
                                model_management.interrupt_current_processing()
                        return currentTask

                    def skip_clicked(currentTask):
                        import ldm_patched.modules.model_management as model_management
                        with model_management.interrupt_processing_mutex:
                            currentTask.last_stop = 'skip'
                            if currentTask.processing:
                                model_management.interrupt_current_processing()
                        return currentTask

                    stop_button.click(stop_clicked, inputs=currentTask, outputs=currentTask, queue=False, show_progress=False, _js='cancelGenerateForever')
                    skip_button.click(skip_clicked, inputs=currentTask, outputs=currentTask, queue=False, show_progress=False)
            with gr.Row(elem_classes='advanced_check_row'):
                input_image_checkbox = gr.Checkbox(label='Input Image', value=modules.config.default_image_prompt_checkbox, container=False, elem_classes='min_check')
                enhance_checkbox = gr.Checkbox(label='Enhance', value=modules.config.default_enhance_checkbox, container=False, elem_classes='min_check')
                advanced_checkbox = gr.Checkbox(label='Advanced', value=modules.config.default_advanced_checkbox, container=False, elem_classes='min_check')
            with gr.Row(visible=modules.config.default_image_prompt_checkbox) as image_input_panel:
                with gr.Tabs(selected=modules.config.default_selected_image_input_tab_id):
                    with gr.Tab(label='Upscale or Variation', id='uov_tab') as uov_tab:
                        with gr.Row():
                            with gr.Column():
                                uov_input_image = grh.Image(label='Image', source='upload', type='numpy', show_label=False)
                            with gr.Column():
                                cpp_upscale = [flags.upscale_seedvr] if args_manager.args.sd_cpp else []
                                uov_method = gr.Radio(label='Upscale or Variation:', choices=[*flags.uov_list, *cpp_upscale],
                                                      value=modules.config.default_uov_method)
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/390" target="_blank">\U0001F4D4 Documentation</a>')
                    with gr.Tab(label='Image Prompt', id='ip_tab') as ip_tab:
                        with gr.Row():
                            ip_images = []
                            ip_types = []
                            ip_type_choices = [kind for kind in flags.ip_list
                                               if args_manager.args.sd_cpp or kind != flags.cn_control_map]
                            ip_stops = []
                            ip_weights = []
                            ip_ctrls = []
                            ip_ad_cols = []
                            for image_count in range(modules.config.default_controlnet_image_count):
                                image_count += 1
                                with gr.Column():
                                    ip_image = grh.Image(label='Image', source='upload', type='numpy', show_label=False, height=300, value=modules.config.default_ip_images[image_count])
                                    ip_images.append(ip_image)
                                    ip_ctrls.append(ip_image)
                                    with gr.Column(visible=modules.config.default_image_prompt_advanced_checkbox) as ad_col:
                                        with gr.Row():
                                            ip_stop = gr.Slider(label='Stop At', minimum=0.0, maximum=1.0, step=0.001, value=modules.config.default_ip_stop_ats[image_count])
                                            ip_stops.append(ip_stop)
                                            ip_ctrls.append(ip_stop)

                                            ip_weight = gr.Slider(label='Weight', minimum=0.0, maximum=2.0, step=0.001, value=modules.config.default_ip_weights[image_count])
                                            ip_weights.append(ip_weight)
                                            ip_ctrls.append(ip_weight)

                                        ip_type = gr.Radio(label='Type', choices=ip_type_choices,
                                                           value=modules.config.default_ip_types[image_count], container=False)
                                        ip_types.append(ip_type)
                                        ip_ctrls.append(ip_type)

                                        ip_type.change(lambda x: flags.default_parameters[x], inputs=[ip_type], outputs=[ip_stop, ip_weight], queue=False, show_progress=False)
                                    ip_ad_cols.append(ad_col)
                        ip_advanced = gr.Checkbox(label='Advanced', value=modules.config.default_image_prompt_advanced_checkbox, container=False)
                        gr.HTML('* \"Image Prompt\" is powered by Fooocus Image Mixture Engine (v1.0.1). <a href="https://github.com/lllyasviel/Fooocus/discussions/557" target="_blank">\U0001F4D4 Documentation</a>')

                        def ip_advance_checked(x):
                            return [gr.update(visible=x)] * len(ip_ad_cols) + \
                                [flags.default_ip] * len(ip_types) + \
                                [flags.default_parameters[flags.default_ip][0]] * len(ip_stops) + \
                                [flags.default_parameters[flags.default_ip][1]] * len(ip_weights)

                        ip_advanced.change(ip_advance_checked, inputs=ip_advanced,
                                           outputs=ip_ad_cols + ip_types + ip_stops + ip_weights,
                                           queue=False, show_progress=False)

                    with gr.Tab(label='Inpaint or Outpaint', id='inpaint_tab') as inpaint_tab:
                        with gr.Row():
                            with gr.Column():
                                inpaint_input_image = grh.Image(label='Image', source='upload', type='numpy', tool='sketch', height=500, brush_color="#FFFFFF", elem_id='inpaint_canvas', show_label=False)
                                inpaint_advanced_masking_checkbox = gr.Checkbox(label='Enable Advanced Masking Features', value=modules.config.default_inpaint_advanced_masking_checkbox)
                                inpaint_mode = gr.Dropdown(choices=modules.flags.inpaint_options, value=modules.config.default_inpaint_method, label='Method')
                                inpaint_additional_prompt = gr.Textbox(placeholder="Describe what you want to inpaint.", elem_id='inpaint_additional_prompt', label='Inpaint Additional Prompt', visible=False)
                                outpaint_selections = gr.CheckboxGroup(choices=['Left', 'Right', 'Top', 'Bottom'], value=[], label='Outpaint Direction')
                                example_inpaint_prompts = gr.Dataset(samples=modules.config.example_inpaint_prompts,
                                                                     label='Additional Prompt Quick List',
                                                                     components=[inpaint_additional_prompt],
                                                                     visible=False)
                                gr.HTML('* Powered by Fooocus Inpaint Engine <a href="https://github.com/lllyasviel/Fooocus/discussions/414" target="_blank">\U0001F4D4 Documentation</a>')
                                example_inpaint_prompts.click(lambda x: x[0], inputs=example_inpaint_prompts, outputs=inpaint_additional_prompt, show_progress=False, queue=False)

                            mask_generation_model_info_text = (
                                '**Mask generation models**\n\n'
                                '- `u2net` - General foreground and background separation with solid quality.\n'
                                '- `u2netp` - Smaller and faster U2Net variant with less precise boundaries.\n'
                                '- `u2net_human_seg` - Specialized for people and human silhouettes.\n'
                                '- `u2net_cloth_seg` - Specialized for full, upper, or lower clothing regions.\n'
                                '- `silueta` - Compact general-purpose foreground segmentation.\n'
                                '- `isnet-general-use` - Detailed general-purpose foreground and background masks.\n'
                                '- `isnet-anime` - Specialized for anime characters and illustrations.\n'
                                '- `sam` - Detection Prompt object masks using GroundingDINO and SAM 1.\n'
                                '- `sam3` - Recommended latest Detection Prompt model; uses the local SAM 3 '
                                'worker and falls back to SAM 1 when unavailable.'
                            )
                            sam_model_info_text = (
                                '**SAM 1 model variants**\n\n'
                                '- `vit_b` - Fastest and lightest; recommended fallback for most systems.\n'
                                '- `vit_l` - More accurate boundaries with higher VRAM use and slower processing.\n'
                                '- `vit_h` - Highest classic SAM detail, but also the largest and slowest option.\n\n'
                                '*When SAM 3 is selected, this setting is used only for the automatic SAM 1 fallback.*'
                            )

                            def toggle_model_info(is_visible):
                                next_visible = not is_visible
                                return gr.update(visible=next_visible), next_visible

                            def attach_model_info(button, info_text):
                                info_visible = gr.State(False)
                                with gr.Column(
                                        visible=False,
                                        elem_classes='model_info_panel') as info_panel:
                                    close_button = gr.Button(
                                        value='\u00d7',
                                        size='sm',
                                        min_width=22,
                                        scale=0,
                                        elem_classes='model_info_close_button')
                                    gr.Markdown(
                                        value=info_text,
                                        elem_classes='model_info_content')
                                button.click(
                                    toggle_model_info,
                                    inputs=info_visible,
                                    outputs=[info_panel, info_visible],
                                    queue=False,
                                    show_progress=False)
                                close_button.click(
                                    lambda: (gr.update(visible=False), False),
                                    outputs=[info_panel, info_visible],
                                    queue=False,
                                    show_progress=False)
                                return info_panel

                            with gr.Column(visible=modules.config.default_inpaint_advanced_masking_checkbox) as inpaint_mask_generation_col:
                                inpaint_mask_image = grh.Image(label='Mask Upload', source='upload', type='numpy', tool='sketch', height=500, brush_color="#FFFFFF", mask_opacity=1, elem_id='inpaint_mask_canvas')
                                invert_mask_checkbox = gr.Checkbox(label='Invert Mask When Generating', value=modules.config.default_invert_mask_checkbox)
                                with gr.Row(equal_height=True):
                                    inpaint_mask_model = gr.Dropdown(
                                        label='Mask generation model',
                                        choices=flags.inpaint_mask_model_choices,
                                        value=flags.display_inpaint_mask_model(
                                            modules.config.default_inpaint_mask_model),
                                        scale=12)
                                    inpaint_mask_model_info_button = gr.Button(
                                        value='i',
                                        size='sm',
                                        min_width=22,
                                        scale=0,
                                        elem_classes='model_info_button')
                                inpaint_mask_model_info = attach_model_info(
                                    inpaint_mask_model_info_button,
                                    mask_generation_model_info_text)
                                inpaint_mask_cloth_category = gr.Dropdown(label='Cloth category',
                                                             choices=flags.inpaint_mask_cloth_category,
                                                             value=modules.config.default_inpaint_mask_cloth_category,
                                                             visible=False)
                                inpaint_mask_dino_prompt_text = gr.Textbox(
                                    label='Detection prompt', value='',
                                    visible=modules.config.default_inpaint_mask_model in ['sam', 'sam3'],
                                    info='Use singular whenever possible',
                                    placeholder='Describe what you want to detect.')
                                example_inpaint_mask_dino_prompt_text = gr.Dataset(
                                    samples=modules.config.example_enhance_detection_prompts,
                                    label='Detection Prompt Quick List',
                                    components=[inpaint_mask_dino_prompt_text],
                                    visible=modules.config.default_inpaint_mask_model in ['sam', 'sam3'])
                                example_inpaint_mask_dino_prompt_text.click(lambda x: x[0],
                                                                            inputs=example_inpaint_mask_dino_prompt_text,
                                                                            outputs=inpaint_mask_dino_prompt_text,
                                                                            show_progress=False, queue=False)

                                with gr.Accordion(
                                        "Advanced options",
                                        visible=modules.config.default_inpaint_mask_model in ['sam', 'sam3'],
                                        open=False) as inpaint_mask_advanced_options:
                                    with gr.Row(equal_height=True):
                                        inpaint_mask_sam_model = gr.Dropdown(
                                            label='SAM model',
                                            choices=flags.inpaint_mask_sam_model,
                                            value=modules.config.default_inpaint_mask_sam_model,
                                            scale=12)
                                        inpaint_sam_info_button = gr.Button(
                                            value='i',
                                            size='sm',
                                            min_width=22,
                                            scale=0,
                                            elem_classes='model_info_button')
                                    inpaint_sam_info = attach_model_info(
                                        inpaint_sam_info_button,
                                        sam_model_info_text)
                                    inpaint_mask_box_threshold = gr.Slider(label="Box Threshold", minimum=0.0, maximum=1.0, value=0.3, step=0.05)
                                    inpaint_mask_text_threshold = gr.Slider(label="Text Threshold", minimum=0.0, maximum=1.0, value=0.25, step=0.05)
                                    inpaint_mask_sam_max_detections = gr.Slider(label="Maximum number of detections", info="Set to 0 to detect all", minimum=0, maximum=10, value=modules.config.default_sam_max_detections, step=1, interactive=True)
                                generate_mask_button = gr.Button(value='Generate mask from image')

                                def generate_mask(image, mask_model, cloth_category, dino_prompt_text, sam_model, box_threshold, text_threshold, sam_max_detections, dino_erode_or_dilate, dino_debug):
                                    from extras.inpaint_mask import generate_mask_from_image, SAMOptions

                                    mask_model = flags.normalize_inpaint_mask_model(mask_model)
                                    extras = {}
                                    sam_options = None
                                    if mask_model == 'u2net_cloth_seg':
                                        extras['cloth_category'] = cloth_category
                                    elif mask_model in ['sam', 'sam3']:
                                        sam_options = SAMOptions(
                                            dino_prompt=dino_prompt_text,
                                            dino_box_threshold=box_threshold,
                                            dino_text_threshold=text_threshold,
                                            dino_erode_or_dilate=dino_erode_or_dilate,
                                            dino_debug=dino_debug,
                                            max_detections=sam_max_detections,
                                            model_type=sam_model
                                        )

                                    mask, _, _, _ = generate_mask_from_image(image, mask_model, extras, sam_options)

                                    return mask


                                inpaint_mask_model.change(lambda x: [gr.update(visible=flags.normalize_inpaint_mask_model(x) == 'u2net_cloth_seg')] +
                                                                    [gr.update(visible=flags.normalize_inpaint_mask_model(x) in ['sam', 'sam3'])] * 2 +
                                                                    [gr.Dataset.update(visible=flags.normalize_inpaint_mask_model(x) in ['sam', 'sam3'],
                                                                                       samples=modules.config.example_enhance_detection_prompts)],
                                                          inputs=inpaint_mask_model,
                                                          outputs=[inpaint_mask_cloth_category,
                                                                   inpaint_mask_dino_prompt_text,
                                                                   inpaint_mask_advanced_options,
                                                                   example_inpaint_mask_dino_prompt_text],
                                                          queue=False, show_progress=False)

                    with gr.Tab(label='Describe', id='describe_tab') as describe_tab:
                        with gr.Row():
                            with gr.Column():
                                describe_input_image = grh.Image(label='Image', source='upload', type='numpy', show_label=False)
                            with gr.Column():
                                describe_methods = gr.CheckboxGroup(
                                    label='Content Type',
                                    choices=flags.describe_types,
                                    value=modules.config.default_describe_content_type)
                                describe_apply_styles = gr.Checkbox(label='Apply Styles', value=modules.config.default_describe_apply_prompts_checkbox)
                                describe_btn = gr.Button(value='Describe this Image into Prompt')
                                describe_image_size = gr.Textbox(label='Image Size and Recommended Size', elem_id='describe_image_size', visible=False)
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/1363" target="_blank">\U0001F4D4 Documentation</a>')

                                def trigger_show_image_properties(image):
                                    value = modules.util.get_image_size_info(image, modules.flags.sdxl_aspect_ratios)
                                    return gr.update(value=value, visible=True)

                                describe_input_image.upload(trigger_show_image_properties, inputs=describe_input_image,
                                                            outputs=describe_image_size, show_progress=False, queue=False)

                    with gr.Tab(label='Enhance', id='enhance_tab') as enhance_tab:
                        with gr.Row():
                            with gr.Column():
                                enhance_input_image = grh.Image(label='Use with Enhance, skips image generation', source='upload', type='numpy')
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/3281" target="_blank">\U0001F4D4 Documentation</a>')

                    with gr.Tab(label='Metadata', id='metadata_tab') as metadata_tab:
                        with gr.Column():
                            metadata_input_image = grh.Image(label='For images created by Fooocus', source='upload', type='pil')
                            metadata_json = gr.JSON(label='Metadata')
                            metadata_import_button = gr.Button(value='Apply Metadata')

                        def trigger_metadata_preview(file):
                            parameters, metadata_scheme = modules.meta_parser.read_info_from_image(file)

                            results = {}
                            if parameters is not None:
                                results['parameters'] = parameters

                            if isinstance(metadata_scheme, flags.MetadataScheme):
                                results['metadata_scheme'] = metadata_scheme.value

                            return results

                        metadata_input_image.upload(trigger_metadata_preview, inputs=metadata_input_image,
                                                    outputs=metadata_json, queue=False, show_progress=True)

            with gr.Row(visible=modules.config.default_enhance_checkbox) as enhance_input_panel:
                with gr.Tabs():
                    with gr.Tab(label='Upscale or Variation'):
                        with gr.Row():
                            with gr.Column():
                                enhance_uov_method = gr.Radio(label='Upscale or Variation:', choices=[*flags.uov_list, *cpp_upscale],
                                                              value=modules.config.default_enhance_uov_method)
                                enhance_uov_processing_order = gr.Radio(label='Order of Processing',
                                                                        info='Use before to enhance small details and after to enhance large areas.',
                                                                        choices=flags.enhancement_uov_processing_order,
                                                                        value=modules.config.default_enhance_uov_processing_order)
                                enhance_uov_prompt_type = gr.Radio(label='Prompt',
                                                                   info='Choose which prompt to use for Upscale or Variation.',
                                                                   choices=flags.enhancement_uov_prompt_types,
                                                                   value=modules.config.default_enhance_uov_prompt_type,
                                                                   visible=modules.config.default_enhance_uov_processing_order == flags.enhancement_uov_after)

                                enhance_uov_processing_order.change(lambda x: gr.update(visible=x == flags.enhancement_uov_after),
                                                                    inputs=enhance_uov_processing_order,
                                                                    outputs=enhance_uov_prompt_type,
                                                                    queue=False, show_progress=False)
                                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/3281" target="_blank">\U0001F4D4 Documentation</a>')

                    enhance_ctrls = []
                    enhance_inpaint_mode_ctrls = []
                    enhance_inpaint_engine_ctrls = []
                    enhance_inpaint_update_ctrls = []
                    for index in range(modules.config.default_enhance_tabs):
                        with gr.Tab(label=f'#{index + 1}') as enhance_tab_item:
                            enhance_enabled = gr.Checkbox(label='Enable', value=False, elem_classes='min_check',
                                                          container=False)

                            enhance_mask_dino_prompt_text = gr.Textbox(label='Detection prompt',
                                                                       info='Use singular whenever possible',
                                                                       placeholder='Describe what you want to detect.',
                                                                       interactive=True,
                                                                       visible=modules.config.default_enhance_inpaint_mask_model in ['sam', 'sam3'])
                            example_enhance_mask_dino_prompt_text = gr.Dataset(
                                samples=modules.config.example_enhance_detection_prompts,
                                label='Detection Prompt Quick List',
                                components=[enhance_mask_dino_prompt_text],
                                visible=modules.config.default_enhance_inpaint_mask_model in ['sam', 'sam3'])
                            example_enhance_mask_dino_prompt_text.click(lambda x: x[0],
                                                                        inputs=example_enhance_mask_dino_prompt_text,
                                                                        outputs=enhance_mask_dino_prompt_text,
                                                                        show_progress=False, queue=False)

                            enhance_prompt = gr.Textbox(label="Enhancement positive prompt",
                                                        placeholder="Uses original prompt instead if empty.",
                                                        elem_id='enhance_prompt')
                            enhance_negative_prompt = gr.Textbox(label="Enhancement negative prompt",
                                                                 placeholder="Uses original negative prompt instead if empty.",
                                                                 elem_id='enhance_negative_prompt')

                            with gr.Accordion("Detection", open=False):
                                with gr.Row(equal_height=True):
                                    enhance_mask_model = gr.Dropdown(
                                        label='Mask generation model',
                                        choices=flags.inpaint_mask_model_choices,
                                        value=flags.display_inpaint_mask_model(
                                            modules.config.default_enhance_inpaint_mask_model),
                                        scale=12)
                                    enhance_mask_model_info_button = gr.Button(
                                        value='i',
                                        size='sm',
                                        min_width=22,
                                        scale=0,
                                        elem_classes='model_info_button')
                                enhance_mask_model_info = attach_model_info(
                                    enhance_mask_model_info_button,
                                    mask_generation_model_info_text)
                                enhance_mask_cloth_category = gr.Dropdown(label='Cloth category',
                                                                          choices=flags.inpaint_mask_cloth_category,
                                                                          value=modules.config.default_inpaint_mask_cloth_category,
                                                                          visible=modules.config.default_enhance_inpaint_mask_model == 'u2net_cloth_seg',
                                                                          interactive=True)

                                with gr.Accordion("SAM Options",
                                                  visible=modules.config.default_enhance_inpaint_mask_model in ['sam', 'sam3'],
                                                  open=False) as sam_options:
                                    with gr.Row(equal_height=True):
                                        enhance_mask_sam_model = gr.Dropdown(
                                            label='SAM model',
                                            choices=flags.inpaint_mask_sam_model,
                                            value=modules.config.default_inpaint_mask_sam_model,
                                            interactive=True,
                                            scale=12)
                                        enhance_sam_info_button = gr.Button(
                                            value='i',
                                            size='sm',
                                            min_width=22,
                                            scale=0,
                                            elem_classes='model_info_button')
                                    enhance_sam_info = attach_model_info(
                                        enhance_sam_info_button,
                                        sam_model_info_text)
                                    enhance_mask_box_threshold = gr.Slider(label="Box Threshold", minimum=0.0,
                                                                           maximum=1.0, value=0.3, step=0.05,
                                                                           interactive=True)
                                    enhance_mask_text_threshold = gr.Slider(label="Text Threshold", minimum=0.0,
                                                                            maximum=1.0, value=0.25, step=0.05,
                                                                            interactive=True)
                                    enhance_mask_sam_max_detections = gr.Slider(label="Maximum number of detections",
                                                                                info="Set to 0 to detect all",
                                                                                minimum=0, maximum=10,
                                                                                value=modules.config.default_sam_max_detections,
                                                                                step=1, interactive=True)

                            with gr.Accordion("Inpaint", visible=True, open=False):
                                enhance_inpaint_mode = gr.Dropdown(choices=modules.flags.inpaint_options,
                                                                   value=modules.config.default_inpaint_method,
                                                                   label='Method', interactive=True)
                                enhance_inpaint_disable_initial_latent = gr.Checkbox(
                                    label='Disable initial latent in inpaint', value=False)
                                enhance_inpaint_engine = gr.Dropdown(label='Inpaint Engine',
                                                                     value=modules.config.default_inpaint_engine_version,
                                                                     choices=flags.inpaint_engine_versions,
                                                                     info='Version of Fooocus inpaint model. If set, use performance Quality or Speed (no performance LoRAs) for best results.')
                                enhance_inpaint_strength = gr.Slider(label='Inpaint Denoising Strength',
                                                                     minimum=0.0, maximum=1.0, step=0.001,
                                                                     value=1.0,
                                                                     info='Same as the denoising strength in A1111 inpaint. '
                                                                          'Only used in inpaint, not used in outpaint. '
                                                                          '(Outpaint always use 1.0)')
                                enhance_inpaint_respective_field = gr.Slider(label='Inpaint Respective Field',
                                                                             minimum=0.0, maximum=1.0, step=0.001,
                                                                             value=0.618,
                                                                             info='Controls the context around the masked area. '
                                                                                  'For separate objects, larger values include more of each object\'s surroundings. '
                                                                                  'For combined masks, 0 uses only the masked area and 1 uses the whole image.')
                                enhance_inpaint_erode_or_dilate = gr.Slider(label='Mask Erode or Dilate',
                                                                            minimum=-64, maximum=64, step=1, value=0,
                                                                            info='Positive value will make white area in the mask larger, '
                                                                                 'negative value will make white area smaller. '
                                                                                 '(default is 0, always processed before any mask invert)')
                                enhance_mask_invert = gr.Checkbox(label='Invert Mask', value=False)
                                enhance_separate_objects = gr.Checkbox(
                                    label='Enhance each object separately',
                                    value=modules.config.default_enhance_separate_objects,
                                    info='With SAM or SAM 3, give each detected object its own detail pass. '
                                         'More objects take longer. Inverted masks are processed together.')

                            gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/3281" target="_blank">\U0001F4D4 Documentation</a>')

                        enhance_ctrls += [
                            enhance_enabled,
                            enhance_mask_dino_prompt_text,
                            enhance_prompt,
                            enhance_negative_prompt,
                            enhance_mask_model,
                            enhance_mask_cloth_category,
                            enhance_mask_sam_model,
                            enhance_mask_text_threshold,
                            enhance_mask_box_threshold,
                            enhance_mask_sam_max_detections,
                            enhance_inpaint_disable_initial_latent,
                            enhance_inpaint_engine,
                            enhance_inpaint_strength,
                            enhance_inpaint_respective_field,
                            enhance_inpaint_erode_or_dilate,
                            enhance_mask_invert,
                            enhance_separate_objects
                        ]

                        enhance_inpaint_mode_ctrls += [enhance_inpaint_mode]
                        enhance_inpaint_engine_ctrls += [enhance_inpaint_engine]

                        enhance_inpaint_update_ctrls += [[
                            enhance_inpaint_mode, enhance_inpaint_disable_initial_latent, enhance_inpaint_engine,
                            enhance_inpaint_strength, enhance_inpaint_respective_field
                        ]]

                        enhance_inpaint_mode.change(inpaint_mode_change, inputs=[enhance_inpaint_mode, inpaint_engine_state], outputs=[
                            inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts,
                            enhance_inpaint_disable_initial_latent, enhance_inpaint_engine,
                            enhance_inpaint_strength, enhance_inpaint_respective_field
                        ], show_progress=False, queue=False)

                        enhance_mask_model.change(
                            lambda x: [gr.update(visible=flags.normalize_inpaint_mask_model(x) == 'u2net_cloth_seg')] +
                                      [gr.update(visible=flags.normalize_inpaint_mask_model(x) in ['sam', 'sam3'])] * 2 +
                                      [gr.Dataset.update(visible=flags.normalize_inpaint_mask_model(x) in ['sam', 'sam3'],
                                                         samples=modules.config.example_enhance_detection_prompts)],
                            inputs=enhance_mask_model,
                            outputs=[enhance_mask_cloth_category, enhance_mask_dino_prompt_text, sam_options,
                                     example_enhance_mask_dino_prompt_text],
                            queue=False, show_progress=False)

            switch_js = "(x) => {if(x){viewer_to_bottom(100);viewer_to_bottom(500);}else{viewer_to_top();} return x;}"
            down_js = "() => {viewer_to_bottom();}"

            input_image_checkbox.change(lambda x: gr.update(visible=x), inputs=input_image_checkbox,
                                        outputs=image_input_panel, queue=False, show_progress=False, _js=switch_js)
            ip_advanced.change(lambda: None, queue=False, show_progress=False, _js=down_js)

            current_tab = gr.Textbox(value='uov', visible=False)
            uov_tab.select(lambda: 'uov', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            inpaint_tab.select(lambda: 'inpaint', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            ip_tab.select(lambda: 'ip', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            describe_tab.select(lambda: 'desc', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            enhance_tab.select(lambda: 'enhance', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            metadata_tab.select(lambda: 'metadata', outputs=current_tab, queue=False, _js=down_js, show_progress=False)
            enhance_checkbox.change(lambda x: gr.update(visible=x), inputs=enhance_checkbox,
                                        outputs=enhance_input_panel, queue=False, show_progress=False, _js=switch_js)

        initial_base_model = modules.config.default_base_model_name
        initial_split = getattr(modules.config, 'default_split_backend', None) if not initial_base_model else None
        start_split = initial_split is not None

        initial_index = vars(modules.config).pop('initial_split_index', None)
        if args_manager.args.sd_cpp and initial_index is None:
            initial_index = sd_cpp_split.scan(modules.config)

        def base_model_choices(index=None):
            families = {'SDXL-based': [], 'SD 1.5-based': [], 'SD 2-based': [], 'Other checkpoints': []}
            family_labels = {model_families.FAMILY_SDXL: 'SDXL-based', model_families.FAMILY_SD1: 'SD 1.5-based',
                             model_families.FAMILY_SD2: 'SD 2-based'}
            for name in modules.config.model_filenames:
                family = model_families.detect_model_family(name, modules.config.paths_checkpoints)
                families[family_labels.get(family, 'Other checkpoints')].append(name)
            if args_manager.args.sd_cpp:
                for family, backends in (('FLUX-based', sd_cpp.FLUX_BACKENDS), ('Z-Image', (sd_cpp.Z_IMAGE,)),
                                         ('Krea', (sd_cpp.KREA_TURBO,))):
                    families[family] = [sd_cpp_split.BASE_PREFIX[backend] + name
                                        for backend in backends for name in sd_cpp_split.choices(modules.config, backend, index)[0]]
            families['External API'] = [external_api.API_BASE_MODEL]
            # Both dropdowns use the same snapshot. Never reopen checkpoints
            # just to filter the second pass or enumerate split weights twice.
            choices, second = [], []
            for family, entries in families.items():
                if not entries:
                    continue
                heading = f'{sd_cpp_split.HEADING}{family} \u2500\u2500'
                choices.extend([heading, *entries])
                if family in ('SDXL-based', 'SD 1.5-based'):
                    eligible = [name for name in entries if name.lower().endswith('.safetensors')]
                elif family in ('FLUX-based', 'Z-Image', 'Krea'):
                    eligible = entries
                else:
                    continue
                if eligible:
                    second.extend([heading, *eligible])
            return choices, second

        initial_base_choices, initial_second_choices = base_model_choices(initial_index)
        initial_base_choice = initial_base_model
        if start_split and not initial_index[initial_split][0]:
            initial_split = None
            start_split = False
        if start_split:
            name = next(iter(initial_index[initial_split][0]))
            initial_base_choice = sd_cpp_split.BASE_PREFIX[initial_split] + name
        initial_model_family = model_families.detect_model_family(
            initial_base_model,
            modules.config.paths_checkpoints,
        )
        initial_sd1_mode = initial_model_family == model_families.FAMILY_SD1

        def get_aspect_ratio_state(base_name, current_value):
            family = model_families.detect_model_family(
                base_name,
                modules.config.paths_checkpoints,
            )
            ratios = flags.sd15_aspect_ratios \
                if family == model_families.FAMILY_SD1 \
                else modules.config.available_aspect_ratios
            choices = [modules.config.add_ratio(ratio) for ratio in ratios]
            preferred = modules.config.add_ratio('512*512') \
                if family == model_families.FAMILY_SD1 \
                else modules.config.default_aspect_ratio
            value = model_families.choose_resolution(current_value, choices, preferred)
            return model_families.resolution_choices(choices), value

        def get_performance_state(base_name, current_value):
            family = model_families.detect_model_family(
                base_name,
                modules.config.paths_checkpoints,
            )
            if family == model_families.FAMILY_SD1:
                choices = [
                    choice for choice in flags.performance_selections
                    if not flags.Performance.has_restricted_features(choice[1])
                ]
                allowed_values = [choice[1] for choice in choices]
                value = current_value if current_value in allowed_values else flags.Performance.SPEED.value
                return choices, value
            return flags.performance_selections, current_value

        initial_aspect_choices, initial_aspect_value = get_aspect_ratio_state(
            initial_base_model,
            modules.config.default_aspect_ratio,
        )
        initial_performance_choices, initial_performance_value = get_performance_state(
            initial_base_model,
            modules.config.default_performance,
        )

        with gr.Column(scale=1, visible=modules.config.default_advanced_checkbox) as advanced_column:
            with gr.Tab(label='Settings'):
                if not args_manager.args.disable_preset_selection:
                    preset_selection = gr.Dropdown(label='Preset',
                                                   choices=modules.config.available_presets,
                                                   value=args_manager.args.preset if args_manager.args.preset else "initial",
                                                   interactive=True)

                performance_selection = gr.Radio(label='Performance', visible=not start_split,
                                                 info='* = restricted feature set, intermediate results disabled',
                                                 choices=initial_performance_choices,
                                                 value=initial_performance_value,
                                                 elem_classes='performance_selections')

                def standard_step_label(base, performance):
                    family, _ = sd_cpp_split.base_selection(base)
                    if family:
                        count = sd_cpp.SPLIT_BACKENDS[family][0]
                    else:
                        count = flags.Performance(performance).steps() if performance in flags.Performance.values() else None
                    return f'Standard ({count})' if count else 'Standard'

                with gr.Accordion('Sampling Steps', open=False):
                    overwrite_step = gr.Number(label='Steps', minimum=-1, maximum=flags.MAX_SAMPLING_STEPS, precision=0,
                                               value=modules.config.default_overwrite_step,
                                               info=f'Enter 1 to {flags.MAX_SAMPLING_STEPS} steps, or choose Standard to use the model or performance preset.')
                    with gr.Row():
                        standard_steps_button = gr.Button(value=standard_step_label(initial_base_choice, initial_performance_value),
                                                          size='sm')
                        maximum_steps_button = gr.Button(value='Maximum', size='sm')
                    standard_steps_button.click(lambda: -1, outputs=overwrite_step, queue=False, show_progress=False)

                with gr.Accordion(label='Aspect Ratios', open=False, elem_id='aspect_ratios_accordion') as aspect_ratios_accordion:
                    aspect_ratios_selection = gr.Radio(label='Aspect Ratios', show_label=False,
                                                       choices=initial_aspect_choices,
                                                       value=initial_aspect_value,
                                                       info='width × height',
                                                       elem_classes='aspect_ratios')

                    aspect_ratios_selection.change(lambda x: None, inputs=aspect_ratios_selection, queue=False, show_progress=False, _js='(x)=>{refresh_aspect_ratios_label(x);}')
                    shared.gradio_root.load(lambda x: None, inputs=aspect_ratios_selection, queue=False, show_progress=False, _js='(x)=>{refresh_aspect_ratios_label(x);}')

                with gr.Accordion(label='Compose with boxes', open=False, elem_id='composition_accordion'):
                    if args_manager.args.sd_cpp:
                        gr.Markdown('**CPP** uses the main prompt for the scene, then edits each box in order. '
                                    'Each filled box adds a sampling pass. Later boxes can change overlaps. '
                                    'Use text to image without a refiner or Compare. '
                                    '**Fooocus** uses regional attention in a single pass.')
                    gr.HTML(COMPOSITION_HTML)
                    composition_data = gr.Textbox(value=EMPTY_COMPOSITION, show_label=False,
                                                  elem_id='composition_data', elem_classes='composition-data')
                    composition_data.change(fn=None, inputs=composition_data, outputs=[], queue=False,
                                            _js='(value) => { window.fooocusComposition.load(value); return []; }')

                image_number = gr.Slider(label='Image Number', minimum=1, maximum=modules.config.default_max_image_number, step=1, value=modules.config.default_image_number)

                output_format = gr.Radio(label='Output Format',
                                         choices=flags.OutputFormat.list(),
                                         value=modules.config.default_output_format)

                negative_prompt = gr.Textbox(label='Negative Prompt', show_label=True, placeholder="Type prompt here.",
                                             info='Describing what you do not want to see.', lines=2,
                                             elem_id='negative_prompt', visible=not start_split,
                                             value=modules.config.default_prompt_negative)
                translate_prompts = gr.Checkbox(label='Translate Prompts',
                                                          info='Uses the internet to translate prompts to English.',
                                                          value=False)
                seed_random = gr.Checkbox(label='Random', value=True)
                image_seed = gr.Textbox(label='Seed', value=0, max_lines=1, visible=False) # workaround for https://github.com/gradio-app/gradio/issues/5354

                def random_checked(r):
                    return gr.update(visible=not r)

                def refresh_seed(r, seed_string):
                    if r:
                        return random.randint(constants.MIN_SEED, constants.MAX_SEED)
                    else:
                        try:
                            seed_value = int(seed_string)
                            if constants.MIN_SEED <= seed_value <= constants.MAX_SEED:
                                return seed_value
                        except ValueError:
                            pass
                        return random.randint(constants.MIN_SEED, constants.MAX_SEED)

                seed_random.change(random_checked, inputs=[seed_random], outputs=[image_seed],
                                   queue=False, show_progress=False)

                def update_history_link():
                    if args_manager.args.disable_image_log:
                        return gr.update(value='')

                    return gr.update(value=f'<a href="file={get_current_html_path(output_format)}" target="_blank">\U0001F4DA History Log</a>')

                history_link = gr.HTML()
                shared.gradio_root.load(update_history_link, outputs=history_link, queue=False, show_progress=False)

            with gr.Tab(label='Styles', elem_classes=['style_selections_tab']):
                style_sorter.try_load_sorted_styles(
                    style_names=legal_style_names,
                    default_selected=modules.config.default_styles)

                style_search_bar = gr.Textbox(show_label=False, container=False,
                                              placeholder="\U0001F50E Type here to search styles ...",
                                              value="",
                                              label='Search Styles')
                style_selections = gr.CheckboxGroup(show_label=False, container=False,
                                                    choices=copy.deepcopy(style_sorter.all_styles),
                                                    value=copy.deepcopy(modules.config.default_styles),
                                                    label='Selected Styles',
                                                    elem_classes=['style_selections'])
                gradio_receiver_style_selections = gr.Textbox(elem_id='gradio_receiver_style_selections', visible=False)

                shared.gradio_root.load(lambda: gr.update(choices=copy.deepcopy(style_sorter.all_styles)),
                                        outputs=style_selections)

                style_search_bar.change(style_sorter.search_styles,
                                        inputs=[style_selections, style_search_bar],
                                        outputs=style_selections,
                                        queue=False,
                                        show_progress=False).then(
                    lambda: None, _js='()=>{refresh_style_localization();}')

                gradio_receiver_style_selections.input(style_sorter.sort_styles,
                                                       inputs=style_selections,
                                                       outputs=style_selections,
                                                       queue=False,
                                                       show_progress=False).then(
                    lambda: None, _js='()=>{refresh_style_localization();}')

            with gr.Tab(label='Models'):
                with gr.Group():
                    initial_refiner_model = external_api.select_refiner_for_base(
                        initial_base_model,
                        modules.config.default_refiner_model_name,
                        reset_api_refiner=True)
                    if initial_sd1_mode:
                        initial_refiner_model = 'None'
                    initial_api_mode = initial_base_model == external_api.API_BASE_MODEL
                    device = os.environ.get('FOOOCUS_CPP_DEVICE') if args_manager.args.sd_cpp else None
                    start_cpp = device in ('cuda', 'vulkan')
                    initial_renderer = sd_cpp.SD_CPP if start_cpp else sd_cpp.NATIVE
                    base_model = gr.Dropdown(label='Base Model', choices=initial_base_choices,
                                             value=initial_base_choice, interactive=True)
                    last_base_model = gr.State(initial_base_choice)

                    def keep_valid_base(value, previous):
                        if isinstance(value, str) and value.startswith(sd_cpp_split.HEADING):
                            return gr.update(value=previous), previous
                        return gr.update(), value

                    base_model.change(keep_valid_base, [base_model, last_base_model],
                                      [base_model, last_base_model], queue=False, show_progress=False)
                    for control in (base_model, performance_selection):
                        control.change(standard_step_label, [base_model, performance_selection],
                                       standard_steps_button, queue=False, show_progress=False)
                    native_defaults = (modules.config.default_sampler, modules.config.default_scheduler)
                    initial_samplers, initial_schedulers, initial_sampler, initial_scheduler = backend_sampling(
                        initial_renderer, *native_defaults)
                if args_manager.args.sd_cpp:
                    from modules import sd_cpp_finish

                    def finish_visible(base, backend):
                        return bool(sd_cpp_split.base_selection(base)[0] or
                                    (backend == sd_cpp.SD_CPP and base != external_api.API_BASE_MODEL))

                    with gr.Group(visible=finish_visible(initial_base_choice, initial_renderer)) as finish_group:
                        finish_method = gr.Dropdown(label='After generation', value=flags.disabled, interactive=True,
                                                    choices=[flags.disabled, *sd_cpp_finish.HIGH_RES,
                                                             *sd_cpp_finish.DIFFUSION, *sd_cpp_finish.DIRECT])
                        with gr.Group(visible=False) as finish_settings:
                            with gr.Group(visible=False) as finish_diffusion:
                                hires_info = gr.Markdown(
                                    'High-Res uses the same model and LoRAs for both passes. Only the final image is saved. '
                                    'Use text to image without Refiner, Enhance or boxes. Start with 1.5x and strength 0.25. '
                                    'Enable CPP tiled VAE if decoding runs out of memory.', visible=False)
                                finish_model = gr.Dropdown(
                                    label='Second model', choices=initial_second_choices,
                                    value=None, interactive=True,
                                    info='Uses the finished image and original prompt after Enhance. '
                                         'Base LoRAs and reference images stay in the first pass.')
                                last_finish_model = gr.State(None)
                                finish_model.change(keep_valid_base, [finish_model, last_finish_model],
                                                    [finish_model, last_finish_model], queue=False, show_progress=False)
                                finish_strength = gr.Slider(label='Denoising strength', minimum=0.05, maximum=1.,
                                                            value=0.25, step=0.01,
                                                            info='Lower values preserve more of the source image.')
                                finish_steps = gr.Slider(label='Second pass steps', minimum=0, maximum=flags.MAX_SAMPLING_STEPS,
                                                         step=1, value=0, info='0 uses 8 extra steps for High-Res, '
                                                         'otherwise the model default (12 for SDXL / SD 1.5).')
                            finish_keep = gr.Checkbox(label='Also save intermediate images', value=False)

                    def show_finish_settings(method):
                        native = method in sd_cpp_finish.HIGH_RES
                        return (gr.update(visible=method != flags.disabled),
                                gr.update(visible=native or method in sd_cpp_finish.DIFFUSION),
                                gr.update(visible=native), gr.update(visible=not native), gr.update(visible=not native))

                    finish_method.change(show_finish_settings, finish_method,
                                         [finish_settings, finish_diffusion, hires_info, finish_model, finish_keep],
                                         queue=False, show_progress=False)

                with gr.Accordion('Model Settings', open=False):
                    if args_manager.args.sd_cpp:
                        from modules import classic_source

                        standard_backends = [sd_cpp.NATIVE, sd_cpp.SD_CPP, sd_cpp.COMPARE]
                        legacy_installed = False
                        local_classic = os.getenv('FOOOCUS_CLASSIC_PATH')
                        try:
                            classic_source.sources(classic_source.cache_dir(), local_classic)
                        except (OSError, ValueError):
                            pass
                        else:
                            legacy_installed = True
                        device_info = f'CPP package: {device.upper()}. ' if start_cpp else ''
                        if start_cpp and (initial_sampler, initial_scheduler) != native_defaults:
                            print(f'[sd-cli] Unsupported startup selection. Using {initial_sampler} with {initial_scheduler}.')
                        renderer = gr.Radio(
                            label='Generation backend',
                            choices=standard_backends + ([sd_cpp.ADVANCED] if legacy_installed else []),
                            value=initial_renderer, visible=not start_split,
                            info=device_info +
                                 'CPP supports SDXL with LoRAs, VAE, variations, upscale and masked inpaint/outpaint. '
                                 'Use Standard guidance. For text to image use SD 1.5 alone, or SDXL with a full SDXL or SD 1.5 checkpoint as refiner. LoRAs follow the compatible model. '
                                 'Sharpness, adaptive CFG and ADM adjustments are inactive. '
                                 'Compare uses text to image and the built-in VAE, without previews or Fooocus V2 expansion.')
                        for control in (base_model, renderer):
                            control.change(lambda base, backend: gr.update(visible=finish_visible(base, backend)),
                                           [base_model, renderer], finish_group, queue=False, show_progress=False)
                        cpp_ucache = gr.Checkbox(
                            label='CPP UCache', value=False, visible=start_cpp and not start_split, interactive=True,
                            info='Disables batched CFG. Can slow down sampling if few steps are skipped. Details may change. '
                                 'Requires at least 12 steps with Input Image and Enhance off.')
                        cpp_tiled_vae = gr.Checkbox(
                            label='CPP tiled VAE', value=False, visible=start_cpp or start_split, interactive=True,
                            info='Decode text-to-image results in overlapping tiles to reduce peak GPU memory. '
                                 'Try this if the last step stalls. Colors and details may change slightly. '
                                 'Supports CPP generation and standard masked edits. Some edit modes manage their own decode settings.')
                        def split_controls(backend, description, vae_label):
                            names = sd_cpp_split.choices(modules.config, backend, initial_index)
                            with gr.Group(visible=initial_split == backend) as group:
                                gr.Markdown(description + ' Use the existing Inpaint, Outpaint, Upscale and Enhance controls for edits.')
                                fields = [gr.Dropdown(label=label, choices=row, interactive=True,
                                                      value=next(iter(row), None))
                                          for label, row in zip(['Qwen3-VL 4B' if backend in (sd_cpp.FLUX3_KLEIN, sd_cpp.KREA_TURBO) else 'Qwen3 4B',
                                                                vae_label], names[1:])]
                            return group, *fields

                        z_models, z_encoder, z_vae = split_controls(
                            sd_cpp.Z_IMAGE, '**Z-Image Turbo** · 8 steps · Euler / discrete · CFG 1  \n'
                            'Use Inpaint or Outpaint for masked editing.', 'FLUX VAE')
                        flux_models, flux_encoder, flux_vae = split_controls(
                            sd_cpp.FLUX_KLEIN, '**FLUX.2 Klein 4B** · 4 steps · Euler / flux2 · CFG 1  \n'
                            'For edits, add 1–4 references under Input Image → Image Prompt. '
                            'Use ImagePrompt. Stop At and Weight are inactive.', 'FLUX.2 VAE')

                        flux3_models, flux3_encoder, flux3_vae = split_controls(
                            sd_cpp.FLUX3_KLEIN, '**FLUX.3 Image Klein** / 16 steps / Euler / discrete / CFG 1. '
                            'Use Input Image > Image Prompt to edit with references.', 'FLUX.2 VAE')

                        krea_models, krea_encoder, krea_vae = split_controls(
                            sd_cpp.KREA_TURBO, '**Krea 2 Turbo** / 8 steps by default / Euler / discrete / CFG 1. '
                            'Image Prompt requires a Krea Turbo editing LoRA and a Qwen3-VL vision projector '
                            'when using a separate GGUF encoder.', 'Wan 2.1 VAE')

                    with gr.Group(visible=not start_split) as sd_models:
                        with gr.Row():
                            refiner_model = gr.Dropdown(
                                label='Refiner (Optional, SDXL or SD 1.5)',
                                choices=['None'] + modules.config.model_filenames,
                                value=initial_refiner_model,
                                interactive=not initial_sd1_mode,
                                show_label=True)

                        refiner_switch = gr.Slider(label='Refiner Switch At', minimum=0.1, maximum=1.0, step=0.0001,
                                                   info='Use 0.4 for SD1.5 realistic models; '
                                                        'or 0.667 for SD1.5 anime models; '
                                                        'or 0.8 for XL-refiners; '
                                                        'or any value for switching two SDXL models.',
                                                   value=modules.config.default_refiner_switch,
                                                   visible=initial_refiner_model != 'None' and not initial_api_mode)

                        with gr.Column(visible=initial_api_mode) as api_model_group:
                            api_model = gr.Dropdown(
                                label='External API Model',
                                choices=external_api.get_model_choices(external_api.PROVIDER_FAL),
                                value=external_api.get_default_model_label(external_api.PROVIDER_FAL))
                            api_refine_strength = gr.Slider(
                                label='Local SDXL Refine Strength',
                                minimum=0.05,
                                maximum=0.6,
                                step=0.01,
                                value=0.25,
                                visible=initial_api_mode and initial_refiner_model != 'None',
                                info='Uses the selected full SDXL checkpoint as a local low-denoise image pass.')

                        vae_name = gr.Dropdown(label='VAE', choices=[flags.default_vae] + modules.config.vae_filenames,
                                               value=modules.config.default_vae, show_label=True)

                    def update_model_controls(base_name, refiner_name):
                        is_api = base_name == external_api.API_BASE_MODEL
                        has_refiner = refiner_name != 'None'
                        return (
                            gr.update(visible=is_api),
                            gr.update(visible=has_refiner and not is_api),
                            gr.update(visible=has_refiner and is_api),
                        )

                    def base_model_changed(base_name, refiner_name, current_aspect, current_performance,
                                           reset_api_refiner=False):
                        # The searchable dropdown can briefly be empty while switching checkpoints.
                        if not base_name or base_name.startswith(sd_cpp_split.HEADING) or sd_cpp_split.base_selection(base_name)[0]:
                            return tuple(gr.update() for _ in range(6))
                        family = model_families.detect_model_family(
                            base_name,
                            modules.config.paths_checkpoints,
                        )
                        is_sd1 = family == model_families.FAMILY_SD1
                        if is_sd1:
                            refiner_name = 'None'
                        else:
                            refiner_name = external_api.select_refiner_for_base(
                                base_name, refiner_name, reset_api_refiner=reset_api_refiner)
                        api_group_update, refiner_switch_update, api_refine_update = \
                            update_model_controls(base_name, refiner_name)
                        aspect_choices, aspect_value = get_aspect_ratio_state(
                            base_name, current_aspect)
                        performance_choices, performance_value = get_performance_state(
                            base_name, current_performance)
                        return (
                            api_group_update,
                            gr.update(value=refiner_name, interactive=not is_sd1),
                            refiner_switch_update,
                            api_refine_update,
                            gr.update(choices=aspect_choices, value=aspect_value),
                            gr.update(choices=performance_choices, value=performance_value),
                        )

                    # Reset the refiner only for a manual switch to API mode.
                    base_model.input(
                        lambda base, refiner, aspect, performance: base_model_changed(
                            base, refiner, aspect, performance, reset_api_refiner=True),
                        inputs=[
                            base_model, refiner_model,
                            aspect_ratios_selection, performance_selection,
                        ],
                        outputs=[
                            api_model_group, refiner_model,
                            refiner_switch, api_refine_strength,
                            aspect_ratios_selection, performance_selection,
                        ],
                        show_progress=False,
                        queue=False)
                    refiner_model.change(
                        update_model_controls,
                        inputs=[base_model, refiner_model],
                        outputs=[api_model_group, refiner_switch, api_refine_strength],
                        show_progress=False,
                        queue=False)
                    model_dependent_outputs = [
                        api_model_group, refiner_model,
                        refiner_switch, api_refine_strength,
                        aspect_ratios_selection, performance_selection,
                    ]

                if args_manager.args.sd_cpp:
                    # LoRAs stay accessible while the model settings are collapsed.
                    split_lora_groups = {}

                    def split_lora_controls(backend):
                        with gr.Group(visible=initial_split == backend) as panel:
                            split_lora_groups[backend] = panel
                            lora_fields = []
                            with gr.Accordion('LoRAs', open=False):
                                folder = sd_cpp_split.LORA_FOLDERS[backend]
                                gr.Markdown(f'Place compatible adapters in models/loras/{folder}/.')
                                choices = sd_cpp_split.lora_choices(modules.config.lora_filenames, backend)
                                for i in range(modules.config.default_max_lora_number):
                                    with gr.Row():
                                        enabled = gr.Checkbox(label='Enable', value=True, scale=1)
                                        model = gr.Dropdown(label=f'LoRA {i + 1}', choices=['None', *choices],
                                                            value='None', scale=5)
                                        weight = gr.Slider(label='Weight', minimum=-2, maximum=2, step=.01,
                                                           value=1., scale=4)
                                    lora_fields.extend([enabled, model, weight])
                        return lora_fields

                    z_loras = split_lora_controls(sd_cpp.Z_IMAGE)
                    flux_loras = split_lora_controls(sd_cpp.FLUX_KLEIN)
                    flux3_loras = split_lora_controls(sd_cpp.FLUX3_KLEIN)
                    krea_loras = split_lora_controls(sd_cpp.KREA_TURBO)

                with gr.Group(visible=not start_split) as sd_loras:
                    lora_ctrls = []

                    for i, (enabled, filename, weight) in enumerate(modules.config.default_loras):
                        with gr.Row():
                            lora_enabled = gr.Checkbox(label='Enable', value=enabled,
                                                       elem_classes=['lora_enable', 'min_check'], scale=1)
                            lora_model = gr.Dropdown(label=f'LoRA {i + 1}',
                                                     choices=['None'] + modules.config.lora_filenames, value=filename,
                                                     elem_classes='lora_model', scale=5)
                            lora_weight = gr.Slider(label='Weight', minimum=modules.config.default_loras_min_weight,
                                                    maximum=modules.config.default_loras_max_weight, step=0.01, value=weight,
                                                    elem_classes='lora_weight', scale=5)
                            lora_ctrls += [lora_enabled, lora_model, lora_weight]

                with gr.Row():
                    refresh_files = gr.Button(label='Refresh', value='\U0001f504 Refresh All Files', variant='secondary', elem_classes='refresh_button')

            with gr.Tab(label='API'):
                api_provider = gr.Dropdown(
                    label='Provider',
                    choices=external_api.PROVIDERS,
                    value=external_api.PROVIDER_FAL)
                fal_api_key = gr.Textbox(
                    label='fal.ai API Key',
                    type='password',
                    placeholder='Uses a saved .env key or FAL_KEY when left empty.')
                replicate_api_key = gr.Textbox(
                    label='Replicate API Token',
                    type='password',
                    placeholder='Uses a saved .env key or REPLICATE_API_TOKEN when left empty.',
                    visible=False)
                api_key_status = gr.Markdown(
                    value=f'**Credential status:** '
                          f'{external_api.get_api_key_status(external_api.PROVIDER_FAL)}')
                with gr.Row():
                    save_api_key_button = gr.Button(
                        value='Save key',
                        variant='secondary')
                    delete_api_key_button = gr.Button(
                        value='Delete saved key',
                        variant='secondary')
                api_enhance_prompt = gr.Checkbox(
                    label='Provider Prompt Enhancement',
                    value=True,
                    visible=False)
                api_creativity = gr.Dropdown(
                    label='Krea Creativity',
                    choices=['raw', 'low', 'medium', 'high'],
                    value='medium')
                api_do_not_store = gr.Checkbox(
                    label='Do not store fal.ai inputs and outputs',
                    value=True)

                def render_api_key_status(provider, message=None):
                    status = external_api.get_api_key_status(provider)
                    prefix = f'**{message}**  \n' if message else ''
                    return f'{prefix}**Credential status:** {status}'

                def save_api_key_clicked(provider, fal_key, replicate_key):
                    key = fal_key if provider == external_api.PROVIDER_FAL else replicate_key
                    try:
                        external_api.save_api_key(provider, key)
                    except external_api.ExternalAPIError as exc:
                        return gr.update(), gr.update(), render_api_key_status(
                            provider, f'Could not save key: {exc}')
                    return (
                        gr.update(value=''),
                        gr.update(value=''),
                        render_api_key_status(provider, 'Key saved locally'),
                    )

                def delete_api_key_clicked(provider):
                    try:
                        was_deleted = external_api.delete_saved_api_key(provider)
                    except external_api.ExternalAPIError as exc:
                        return gr.update(), gr.update(), render_api_key_status(
                            provider, f'Could not delete key: {exc}')
                    message = 'Saved key deleted' if was_deleted else 'No saved key was found'
                    return (
                        gr.update(value=''),
                        gr.update(value=''),
                        render_api_key_status(provider, message),
                    )

                save_api_key_button.click(
                    save_api_key_clicked,
                    inputs=[api_provider, fal_api_key, replicate_api_key],
                    outputs=[fal_api_key, replicate_api_key, api_key_status],
                    queue=False,
                    show_progress=False)
                delete_api_key_button.click(
                    delete_api_key_clicked,
                    inputs=api_provider,
                    outputs=[fal_api_key, replicate_api_key, api_key_status],
                    queue=False,
                    show_progress=False)

                def api_provider_changed(provider, current_model):
                    is_fal = provider == external_api.PROVIDER_FAL
                    choices = external_api.get_model_choices(provider)
                    selected = current_model if current_model in choices else choices[0]
                    default_model = external_api.resolve_model(provider, selected)
                    return (
                        gr.update(choices=choices, value=selected),
                        gr.update(visible=is_fal),
                        gr.update(visible=not is_fal),
                        gr.update(visible=is_fal),
                        gr.update(visible=default_model.payload_kind in {
                            'fal_minimax', 'fal_dreamina',
                            'replicate_minimax', 'replicate_dreamina',
                        }),
                        gr.update(visible=default_model.payload_kind == 'fal_krea'),
                        render_api_key_status(provider),
                    )

                api_provider.change(
                    api_provider_changed,
                    inputs=[api_provider, api_model],
                    outputs=[
                        api_model, fal_api_key, replicate_api_key, api_do_not_store,
                        api_enhance_prompt, api_creativity, api_key_status,
                    ],
                    queue=False,
                    show_progress=False)

                def api_model_changed(provider, model_value):
                    model = external_api.resolve_model(provider, model_value)
                    return (
                        gr.update(visible=model.payload_kind in {
                            'fal_minimax', 'fal_dreamina',
                            'replicate_minimax', 'replicate_dreamina',
                        }),
                        gr.update(visible=model.payload_kind == 'fal_krea'),
                    )

                api_model.change(
                    api_model_changed,
                    inputs=[api_provider, api_model],
                    outputs=[api_enhance_prompt, api_creativity],
                    queue=False,
                    show_progress=False)

            with gr.Tab(label='Advanced'):
                guidance_scale = gr.Slider(label='Guidance Scale', minimum=1.0, maximum=30.0, step=0.01,
                                           value=modules.config.default_cfg_scale,
                                           info='Higher value means style is cleaner, vivider, and more artistic.')

                guidance_info_text = (
                    '**Guidance modes**\n\n'
                    '- `Standard` - Original classifier-free guidance; widest compatibility and safest baseline.\n'
                    '- `APG` - Reduces oversaturation and color artifacts at stronger CFG values.\n'
                    '- `CFG++` - Uses sampler-correct renoising for more natural detail; supported by Euler '
                    'and DPM++ 2M samplers.\n'
                    '- `PAG` - Adds structure and detail through perturbed attention and can also work at CFG 1. '
                    'Use PAG Scale to control its strength.\n\n'
                    '*APG and CFG++ require CFG above 1. PAG is disabled automatically when an incompatible '
                    'execution path is active.*'
                )
                deep_cache_info_text = (
                    '**DeepCache profiles**\n\n'
                    '- `off` - Exact UNet execution without feature reuse.\n'
                    '- `conservative` - Reuses features every 2 steps through the middle 20-80% of sampling.\n'
                    '- `balanced` - Reuses features every 3 steps through 15-90%; recommended starting point.\n'
                    '- `aggressive` - Uses a wider 4-step reuse interval through 10-95% for maximum speed.\n\n'
                    '*Higher profiles trade more approximation for speed. DeepCache needs at least 12 steps '
                    'and is bypassed automatically on incompatible workloads.*'
                )
                tomesd_info_text = (
                    '**ToMeSD profiles**\n\n'
                    '- `off` - Full self-attention without token merging.\n'
                    '- `conservative` - Merges 15% of similar tokens for a small speed gain.\n'
                    '- `balanced` - Merges 30%; recommended balance of speed and detail retention.\n'
                    '- `aggressive` - Merges 50% for the largest speed gain and greatest quality risk.\n\n'
                    '*ToMeSD is deterministic and is disabled automatically with PAG or `torch.compile`. '
                    'When combined with ToMeSD, DeepCache is disabled.*'
                )
                sampler_info_text = (
                    '**Sampler options**\n\n'
                    + '\n'.join(
                        f'- `{name}` - {description}'
                        for name, description in flags.sampler_descriptions.items()
                    )
                    + '\n\n*Performance presets may override this selection. GPU variants use GPU-based noise '
                      'and can produce different pixels from their non-GPU counterparts.*'
                )
                scheduler_info_text = (
                    '**Scheduler options**\n\n'
                    + '\n'.join(
                        f'- `{name}` - {description}'
                        for name, description in flags.scheduler_descriptions.items()
                    )
                    + '\n\n*Match specialized schedules such as LCM, TCD, Turbo, and Playground to a compatible '
                      'sampler and model. Fooocus performance presets may override this selection.*'
                )
                if args_manager.args.sd_cpp:
                    sampler_info_text += (
                        '\n\n**stable-diffusion.cpp** offers its own sampler list. '
                        'The Fooocus default `dpmpp_2m_sde_gpu` uses DPM++ 2M SDE with Brownian tree noise. '
                        'For masked edits, choose a sampler other than `ddim`. '
                        'Switch back to Fooocus for UniPC or DPM++ 3M SDE.'
                    )
                    scheduler_info_text += (
                        '\n\n**stable-diffusion.cpp** defaults to Karras. Turbo supports up to 10 schedule steps. '
                        'The Playground v2.5 schedule requires Fooocus.'
                    )

                with gr.Row():
                    with gr.Column(scale=1, min_width=200):
                        with gr.Row(equal_height=True):
                            guidance_mode = gr.Dropdown(
                                label='Guidance',
                                choices=flags.guidance_modes,
                                value=modules.config.default_guidance_mode,
                                scale=12)
                            guidance_info_button = gr.Button(
                                value='i',
                                size='sm',
                                min_width=22,
                                scale=0,
                                elem_classes='model_info_button')
                        guidance_info = attach_model_info(
                            guidance_info_button,
                            guidance_info_text)

                    with gr.Column(scale=1, min_width=200):
                        with gr.Row(equal_height=True):
                            deep_cache_profile = gr.Dropdown(
                                label='DeepCache',
                                choices=flags.deep_cache_profiles,
                                value=modules.config.default_deep_cache_profile,
                                scale=12)
                            deep_cache_info_button = gr.Button(
                                value='i',
                                size='sm',
                                min_width=22,
                                scale=0,
                                elem_classes='model_info_button')
                        deep_cache_info = attach_model_info(
                            deep_cache_info_button,
                            deep_cache_info_text)

                    with gr.Column(scale=1, min_width=200):
                        with gr.Row(equal_height=True):
                            tomesd_profile = gr.Dropdown(
                                label='ToMeSD',
                                choices=flags.tomesd_profiles,
                                value=modules.config.default_tomesd_profile,
                                scale=12)
                            tomesd_info_button = gr.Button(
                                value='i',
                                size='sm',
                                min_width=22,
                                scale=0,
                                elem_classes='model_info_button')
                        tomesd_info = attach_model_info(
                            tomesd_info_button,
                            tomesd_info_text)
                pag_scale = gr.Slider(label='PAG Scale', minimum=0.0, maximum=10.0, step=0.1,
                                      value=modules.config.default_pag_scale,
                                      visible=modules.config.default_guidance_mode == 'PAG')
                guidance_mode.change(lambda mode: gr.update(visible=mode == 'PAG'),
                                     inputs=guidance_mode, outputs=pag_scale,
                                     queue=False, show_progress=False)
                sharpness = gr.Slider(label='Image Sharpness', minimum=0.0, maximum=30.0, step=0.001,
                                      value=modules.config.default_sample_sharpness,
                                      info='Higher value means image and texture are sharper.')
                gr.HTML('<a href="https://github.com/lllyasviel/Fooocus/discussions/117" target="_blank">\U0001F4D4 Documentation</a>')
                dev_mode = gr.Checkbox(label='Developer Debug Mode', value=modules.config.default_developer_debug_mode_checkbox, container=False)

                with gr.Column(visible=modules.config.default_developer_debug_mode_checkbox) as dev_tools:
                    with gr.Tab(label='Debug Tools'):
                        adm_scaler_positive = gr.Slider(label='Positive ADM Guidance Scaler', minimum=0.1, maximum=3.0,
                                                        step=0.001, value=1.5, info='The scaler multiplied to positive ADM (use 1.0 to disable). ')
                        adm_scaler_negative = gr.Slider(label='Negative ADM Guidance Scaler', minimum=0.1, maximum=3.0,
                                                        step=0.001, value=0.8, info='The scaler multiplied to negative ADM (use 1.0 to disable). ')
                        adm_scaler_end = gr.Slider(label='ADM Guidance End At Step', minimum=0.0, maximum=1.0,
                                                   step=0.001, value=0.3,
                                                   info='When to end the guidance from positive/negative ADM. ')

                        refiner_swap_method = gr.Dropdown(label='Refiner swap method', value=flags.refiner_swap_method,
                                                          choices=['joint', 'separate', 'vae'])

                        adaptive_cfg = gr.Slider(label='CFG Mimicking from TSNR', minimum=1.0, maximum=30.0, step=0.01,
                                                 value=modules.config.default_cfg_tsnr,
                                                 info='Enabling Fooocus\'s implementation of CFG mimicking for TSNR '
                                                      '(effective when real CFG > mimicked CFG).')
                        clip_skip = gr.Slider(label='CLIP Skip', minimum=1, maximum=flags.clip_skip_max, step=1,
                                                 value=modules.config.default_clip_skip,
                                                 info='Bypass CLIP layers to avoid overfitting (use 1 to not skip any layers, 2 is recommended).')
                        with gr.Row(equal_height=True):
                            sampler_name = gr.Dropdown(
                                label='Sampler',
                                choices=initial_samplers,
                                value=initial_sampler,
                                scale=12)
                            sampler_info_button = gr.Button(
                                value='i',
                                size='sm',
                                min_width=22,
                                scale=0,
                                elem_classes='model_info_button')
                        sampler_info = attach_model_info(
                            sampler_info_button,
                            sampler_info_text)

                        with gr.Row(equal_height=True):
                            scheduler_name = gr.Dropdown(
                                label='Scheduler',
                                choices=initial_schedulers,
                                value=initial_scheduler,
                                scale=12)
                            scheduler_info_button = gr.Button(
                                value='i',
                                size='sm',
                                min_width=22,
                                scale=0,
                                elem_classes='model_info_button')
                        scheduler_info = attach_model_info(
                            scheduler_info_button,
                            scheduler_info_text)

                        if args_manager.args.sd_cpp:
                            sampling_history = gr.State((initial_renderer, {sd_cpp.NATIVE: native_defaults}))

                            def change_sampling_backend(backend, sampler, scheduler, history, recipe=None):
                                previous, saved = history
                                saved = {**saved, previous: (sampler, scheduler)}
                                show_cpp = backend in (sd_cpp.SD_CPP, sd_cpp.COMPARE)
                                selection = saved.get(backend, (sampler, scheduler))
                                if recipe is not None:
                                    selection = tuple(value if isinstance(value, str) else fallback
                                                      for value, fallback in zip(recipe, selection))
                                samplers, schedulers, method, schedule = backend_sampling(backend, *selection)
                                if (method, schedule) != selection:
                                    gr.Warning(f'This backend does not support the previous selection. '
                                               f'Using {method} with {schedule}.')
                                return (gr.update(choices=samplers, value=method),
                                        gr.update(choices=schedulers, value=schedule),
                                        gr.update(visible=show_cpp),
                                        gr.update(visible=show_cpp or backend in sd_cpp.SPLIT_BACKENDS),
                                        (backend, saved))

                            # Only user switches should restore a previous backend selection.
                            # Recipe imports set choices, values and history in one response.
                            renderer.input(change_sampling_backend,
                                           inputs=[renderer, sampler_name, scheduler_name, sampling_history],
                                           outputs=[sampler_name, scheduler_name, cpp_ucache, cpp_tiled_vae, sampling_history],
                                           queue=False, show_progress=False)

                            model_outputs = [z_models, flux_models, flux3_models, krea_models, sd_models, sd_loras,
                                             renderer, cpp_ucache, cpp_tiled_vae, performance_selection, negative_prompt,
                                             *split_lora_groups.values()]

                            def show_model_controls(base, backend, performance):
                                if isinstance(base, str) and base.startswith(sd_cpp_split.HEADING):
                                    return tuple(gr.update() for _ in model_outputs)
                                family, _ = sd_cpp_split.base_selection(base)
                                sd = family is None
                                cpp = backend in (sd_cpp.SD_CPP, sd_cpp.COMPARE)
                                return (gr.update(visible=family == sd_cpp.Z_IMAGE),
                                        gr.update(visible=family == sd_cpp.FLUX_KLEIN),
                                        gr.update(visible=family == sd_cpp.FLUX3_KLEIN),
                                        gr.update(visible=family == sd_cpp.KREA_TURBO),
                                        gr.update(visible=sd), gr.update(visible=sd),
                                        gr.update(visible=sd), gr.update(visible=cpp and sd),
                                        gr.update(visible=cpp or not sd), gr.update(visible=sd),
                                        gr.update(visible=sd and not flags.Performance.has_restricted_features(performance)),
                                        *(gr.update(visible=family == key) for key in split_lora_groups))

                            base_model.change(show_model_controls, inputs=[base_model, renderer, performance_selection],
                                              outputs=model_outputs,
                                              queue=False, show_progress=False)

                        def sampling_defaults_status(message, sampler, scheduler):
                            return (
                                f'**{message}**  \n'
                                f'Sampler: `{sampler}` | Scheduler: `{scheduler}`'
                            )

                        def save_sampling_defaults_clicked(sampler, scheduler):
                            if sampler in sd_cpp.SAMPLERS and sampler not in flags.sampler_list:
                                return sampling_defaults_status(
                                    'CPP-only samplers cannot be used as the Fooocus startup default.',
                                    sampler, scheduler)
                            try:
                                config_persistence.save_sampling_defaults(
                                    modules.config.config_path,
                                    sampler,
                                    scheduler,
                                )
                            except config_persistence.ConfigPersistenceError as exc:
                                return sampling_defaults_status(
                                    f'Could not save defaults: {exc}',
                                    sampler,
                                    scheduler,
                                )

                            modules.config.default_sampler = sampler
                            modules.config.default_scheduler = scheduler
                            modules.config.config_dict['default_sampler'] = sampler
                            modules.config.config_dict['default_scheduler'] = scheduler
                            return sampling_defaults_status(
                                'Saved as startup default',
                                sampler,
                                scheduler,
                            )

                        def reset_sampling_defaults_clicked(current_sampler, current_scheduler):
                            sampler = flags.factory_default_sampler
                            scheduler = flags.factory_default_scheduler
                            try:
                                config_persistence.reset_sampling_defaults(
                                    modules.config.config_path
                                )
                            except config_persistence.ConfigPersistenceError as exc:
                                return (
                                    gr.update(),
                                    gr.update(),
                                    sampling_defaults_status(
                                        f'Could not reset defaults: {exc}',
                                        current_sampler,
                                        current_scheduler,
                                    ),
                                )

                            modules.config.default_sampler = sampler
                            modules.config.default_scheduler = scheduler
                            modules.config.config_dict['default_sampler'] = sampler
                            modules.config.config_dict['default_scheduler'] = scheduler
                            return (
                                gr.update(value=sampler),
                                gr.update(value=scheduler),
                                sampling_defaults_status(
                                    'Factory defaults restored',
                                    sampler,
                                    scheduler,
                                ),
                            )

                        with gr.Row():
                            set_sampling_defaults_button = gr.Button(
                                value='Set as default',
                                variant='secondary')
                            reset_sampling_defaults_button = gr.Button(
                                value='Reset to factory defaults',
                                variant='secondary')
                        sampling_defaults_message = gr.Markdown(
                            value=sampling_defaults_status(
                                'Current startup default',
                                modules.config.default_sampler,
                                modules.config.default_scheduler,
                            )
                        )
                        set_sampling_defaults_button.click(
                            save_sampling_defaults_clicked,
                            inputs=[sampler_name, scheduler_name],
                            outputs=sampling_defaults_message,
                            queue=False,
                            show_progress=False)
                        reset_sampling_defaults_button.click(
                            reset_sampling_defaults_clicked,
                            inputs=[sampler_name, scheduler_name],
                            outputs=[
                                sampler_name,
                                scheduler_name,
                                sampling_defaults_message,
                            ],
                            queue=False,
                            show_progress=False)

                        generate_image_grid = gr.Checkbox(label='Generate Image Grid for Each Batch',
                                                          info='(Experimental) This may cause performance problems on some computers and certain internet conditions.',
                                                          value=False)

                        overwrite_switch = gr.Slider(label='Forced Overwrite of Refiner Switch Step',
                                                     minimum=-1, maximum=flags.MAX_SAMPLING_STEPS, step=1,
                                                     value=modules.config.default_overwrite_switch,
                                                     info='Set as -1 to disable. For developer debugging.')
                        overwrite_width = gr.Slider(label='Forced Overwrite of Generating Width',
                                                    minimum=-1, maximum=2048, step=1, value=-1,
                                                    info='Set as -1 to disable. For developer debugging. '
                                                         'Results will be worse for non-standard numbers that SDXL is not trained on.')
                        overwrite_height = gr.Slider(label='Forced Overwrite of Generating Height',
                                                     minimum=-1, maximum=2048, step=1, value=-1,
                                                     info='Set as -1 to disable. For developer debugging. '
                                                          'Results will be worse for non-standard numbers that SDXL is not trained on.')
                        overwrite_vary_strength = gr.Slider(label='Forced Overwrite of Denoising Strength of "Vary"',
                                                            minimum=-1, maximum=1.0, step=0.001, value=-1,
                                                            info='Set as negative number to disable. For developer debugging.')
                        overwrite_upscale_strength = gr.Slider(label='Forced Overwrite of Denoising Strength of "Upscale"',
                                                               minimum=-1, maximum=1.0, step=0.001,
                                                               value=modules.config.default_overwrite_upscale,
                                                               info='Set as negative number to disable. For developer debugging.')

                        disable_preview = gr.Checkbox(label='Disable Preview', value=modules.config.default_black_out_nsfw,
                                                      interactive=not modules.config.default_black_out_nsfw,
                                                      info='Disable preview during generation.')
                        disable_intermediate_results = gr.Checkbox(label='Disable Intermediate Results',
                                                      value=flags.Performance.has_restricted_features(modules.config.default_performance),
                                                      info='Disable intermediate results during generation, only show final gallery.')

                        disable_seed_increment = gr.Checkbox(label='Disable seed increment',
                                                             info='Disable automatic seed increment when image number is > 1.',
                                                             value=False)
                        read_wildcards_in_order = gr.Checkbox(label="Read wildcards in order", value=False)

                        black_out_nsfw = gr.Checkbox(label='Black Out NSFW', value=modules.config.default_black_out_nsfw,
                                                     interactive=not modules.config.default_black_out_nsfw,
                                                     info='Use black image if NSFW is detected.')

                        black_out_nsfw.change(lambda x: gr.update(value=x, interactive=not x),
                                              inputs=black_out_nsfw, outputs=disable_preview, queue=False,
                                              show_progress=False)

                        if not args_manager.args.disable_image_log:
                            save_final_enhanced_image_only = gr.Checkbox(label='Save only final enhanced image',
                                                                         value=modules.config.default_save_only_final_enhanced_image)

                        if not args_manager.args.disable_metadata:
                            save_metadata_to_images = gr.Checkbox(label='Save Metadata to Images', value=modules.config.default_save_metadata_to_images,
                                                                  info='Adds parameters to generated images allowing manual regeneration.')
                            metadata_scheme = gr.Radio(label='Metadata Scheme', choices=flags.metadata_scheme, value=modules.config.default_metadata_scheme,
                                                       info='Image Prompt parameters are not included. Use png and a1111 for compatibility with Civitai.',
                                                       visible=modules.config.default_save_metadata_to_images)

                            save_metadata_to_images.change(lambda x: gr.update(visible=x), inputs=[save_metadata_to_images], outputs=[metadata_scheme],
                                                           queue=False, show_progress=False)

                    with gr.Tab(label='Control'):
                        debugging_cn_preprocessor = gr.Checkbox(label='Debug Preprocessors', value=False,
                                                                info='See the results from preprocessors.')
                        skipping_cn_preprocessor = gr.Checkbox(label='Skip Preprocessors', value=False,
                                                               info='Do not preprocess images. (Inputs are already canny/depth/cropped-face/etc.)')

                        mixing_image_prompt_and_vary_upscale = gr.Checkbox(label='Mixing Image Prompt and Vary/Upscale',
                                                                           value=False)
                        mixing_image_prompt_and_inpaint = gr.Checkbox(label='Mixing Image Prompt and Inpaint',
                                                                      value=False)

                        controlnet_softness = gr.Slider(label='Softness of ControlNet', minimum=0.0, maximum=1.0,
                                                        step=0.001, value=0.25,
                                                        info='Similar to the Control Mode in A1111 (use 0.0 to disable). ')

                        with gr.Tab(label='Canny'):
                            canny_low_threshold = gr.Slider(label='Canny Low Threshold', minimum=1, maximum=255,
                                                            step=1, value=64)
                            canny_high_threshold = gr.Slider(label='Canny High Threshold', minimum=1, maximum=255,
                                                             step=1, value=128)

                    with gr.Tab(label='Inpaint'):
                        debugging_inpaint_preprocessor = gr.Checkbox(label='Debug Inpaint Preprocessing', value=False)
                        debugging_enhance_masks_checkbox = gr.Checkbox(label='Debug Enhance Masks', value=False,
                                                                       info='Show enhance masks in preview and final results')
                        debugging_dino = gr.Checkbox(label='Debug GroundingDINO', value=False,
                                                     info='Use GroundingDINO boxes instead of more detailed SAM masks')
                        inpaint_disable_initial_latent = gr.Checkbox(label='Disable initial latent in inpaint', value=False)
                        inpaint_engine = gr.Dropdown(label='Inpaint Engine',
                                                     value=modules.config.default_inpaint_engine_version,
                                                     choices=flags.inpaint_engine_versions,
                                                     info='Version of Fooocus inpaint model. If set, use performance Quality or Speed (no performance LoRAs) for best results.')
                        inpaint_strength = gr.Slider(label='Inpaint Denoising Strength',
                                                     minimum=0.0, maximum=1.0, step=0.001, value=1.0,
                                                     info='Fooocus outpaint always uses full denoising. '
                                                          'Only the basic sd-cli fallback maps 1.0 to 0.70 for outpaint '
                                                          'and 0.72 for inpaint with the initial image retained. '
                                                          'Lower values are passed through to sd-cli.')
                        inpaint_respective_field = gr.Slider(label='Inpaint Respective Field',
                                                             minimum=0.0, maximum=1.0, step=0.001, value=0.618,
                                                             info='The area to inpaint. '
                                                                  'Value 0 is same as "Only Masked" in A1111. '
                                                                  'Value 1 is same as "Whole Image" in A1111. '
                                                                  'Only used in inpaint, not used in outpaint. '
                                                                  '(Outpaint always use 1.0)')
                        inpaint_erode_or_dilate = gr.Slider(label='Mask Erode or Dilate',
                                                            minimum=-64, maximum=64, step=1, value=0,
                                                            info='Positive value will make white area in the mask larger, '
                                                                 'negative value will make white area smaller. '
                                                                 '(default is 0, always processed before any mask invert)')
                        dino_erode_or_dilate = gr.Slider(label='GroundingDINO Box Erode or Dilate',
                                                         minimum=-64, maximum=64, step=1, value=0,
                                                         info='Positive value will make white area in the mask larger, '
                                                              'negative value will make white area smaller. '
                                                              '(default is 0, processed before SAM)')

                        inpaint_mask_color = gr.ColorPicker(label='Inpaint brush color', value='#FFFFFF', elem_id='inpaint_brush_color')

                        inpaint_ctrls = [debugging_inpaint_preprocessor, inpaint_disable_initial_latent, inpaint_engine,
                                         inpaint_strength, inpaint_respective_field,
                                         inpaint_advanced_masking_checkbox, invert_mask_checkbox, inpaint_erode_or_dilate]

                        inpaint_advanced_masking_checkbox.change(lambda x: [gr.update(visible=x)] * 2,
                                                                 inputs=inpaint_advanced_masking_checkbox,
                                                                 outputs=[inpaint_mask_image, inpaint_mask_generation_col],
                                                                 queue=False, show_progress=False)

                        inpaint_mask_color.change(lambda x: gr.update(brush_color=x), inputs=inpaint_mask_color,
                                                  outputs=inpaint_input_image,
                                                  queue=False, show_progress=False)

                    with gr.Tab(label='FreeU'):
                        freeu_enabled = gr.Checkbox(label='Enabled', value=False)
                        freeu_b1 = gr.Slider(label='B1', minimum=0, maximum=2, step=0.01, value=1.01)
                        freeu_b2 = gr.Slider(label='B2', minimum=0, maximum=2, step=0.01, value=1.02)
                        freeu_s1 = gr.Slider(label='S1', minimum=0, maximum=4, step=0.01, value=0.99)
                        freeu_s2 = gr.Slider(label='S2', minimum=0, maximum=4, step=0.01, value=0.95)
                        freeu_ctrls = [freeu_enabled, freeu_b1, freeu_b2, freeu_s1, freeu_s2]

                def dev_mode_checked(r):
                    return gr.update(visible=r)

                dev_mode.change(dev_mode_checked, inputs=[dev_mode], outputs=[dev_tools],
                                queue=False, show_progress=False)

                def refresh_files_clicked(*current):
                    modules.config.update_files()
                    index = sd_cpp_split.scan(modules.config) if args_manager.args.sd_cpp else None
                    choices, second_choices = base_model_choices(index)
                    results = [gr.update(choices=choices)]
                    results += [gr.update(choices=['None'] + modules.config.model_filenames)]
                    results += [gr.update(choices=[flags.default_vae] + modules.config.vae_filenames)]
                    if not args_manager.args.disable_preset_selection:
                        results += [gr.update(choices=modules.config.available_presets)]
                    for i in range(modules.config.default_max_lora_number):
                        results += [gr.update(interactive=True),
                                    gr.update(choices=['None'] + modules.config.lora_filenames), gr.update()]
                    if index is not None:
                        results.extend(refresh_split_models(index, current))
                        results.extend(all_model_statuses(index))
                        results.append(gr.update(choices=second_choices))
                    return results

                refresh_files_output = [base_model, refiner_model, vae_name]
                if not args_manager.args.disable_preset_selection:
                    refresh_files_output += [preset_selection]
                refresh_inputs = []
                refresh_outputs = refresh_files_output + lora_ctrls
                if not args_manager.args.sd_cpp:
                    refresh_files.click(refresh_files_clicked, refresh_inputs, refresh_outputs,
                                        queue=False, show_progress=False)

                if args_manager.args.sd_cpp:
                    from html import escape
                    from modules import sd_cpp_downloads

                    def refresh_split_models(index, current):
                        rows = [row for backend in sd_cpp.SPLIT_BACKENDS
                                for row in sd_cpp_split.choices(modules.config, backend, index)[1:]]
                        return [gr.update(choices=row, value=value if value in row else next(iter(row), None))
                                for row, value in zip(rows, current)]

                    split_fields = [z_encoder, z_vae, flux_encoder, flux_vae, flux3_encoder, flux3_vae, krea_encoder, krea_vae]

                    def split_lora_updates(*current):
                        results = []
                        for i, backend in enumerate(sd_cpp.SPLIT_BACKENDS):
                            names = ['None', *sd_cpp_split.lora_choices(modules.config.lora_filenames, backend)]
                            count = modules.config.default_max_lora_number
                            results.extend(gr.update(choices=names, value=name if name in names else 'None')
                                           for name in current[i * count:(i + 1) * count])
                        return results

                    adapter_fields = z_loras[1::3] + flux_loras[1::3] + flux3_loras[1::3] + krea_loras[1::3]
                    def model_file_status(backend, index):
                        rows = []
                        missing_bytes = 0
                        for folder, (asset, installed, target) in zip(
                                sd_cpp_downloads.FOLDERS, sd_cpp_downloads.model_files(modules.config, backend, index)):
                            if installed:
                                rows.append(f'- Reuse · {folder} · <code>{escape(str(target))}</code>')
                            else:
                                if target.exists() or target.is_symlink():
                                    rows.append(f'- **Invalid file**: <code>{escape(str(target))}</code>. '
                                                'Move it out of the model folder before retrying.')
                                missing_bytes += asset.size
                                size = f'{asset.size / 10**9:.2f} GB'
                                rows.append(f'- Required: **{asset.filename}** ({size})  ' + chr(10)
                                             + f'  Save to: <code>{escape(str(target))}</code>')
                        summary = (f'{missing_bytes / 10**9:.2f} GB to download' if missing_bytes
                                   else 'All required files found locally')
                        return '**' + summary + '**\n\n' + chr(10).join(rows)

                    def all_model_statuses(index):
                        return [model_file_status(key, index) for key in sd_cpp_downloads.CATALOG]

                    def rescan_models(*current):
                        index = sd_cpp_split.scan(modules.config)
                        choices, second_choices = base_model_choices(index)
                        return [gr.update(choices=choices), *refresh_split_models(index, current),
                                *all_model_statuses(index), gr.update(choices=second_choices)]

                    model_cards = []
                    model_buttons = []
                    file_download_events = []

                    def add_file_download(asset, locate, title=None, filename=None):
                        size = f'{asset.size / 10**9:.2f} GB' if asset.size >= 10**9 else f'{asset.size / 10**6:.0f} MB'
                        description = f'**{escape(title)}** · ' if title else ''
                        gr.Markdown(f'{description}`{filename or asset.filename}` · {size}')
                        with gr.Row():
                            button = gr.Button('Download', size='sm', scale=3)
                            info = gr.Button('i', size='sm', scale=0, min_width=28,
                                             elem_classes='model_info_button')
                        attach_model_info(info, f'[Direct download]({asset.url})  \n'
                                                 f'[Model card and license](https://huggingface.co/{asset.repo})')
                        status = gr.Markdown()
                        confirmation = gr.State(None)
                        with gr.Row(visible=False) as confirm_row:
                            cancel = gr.Button('Cancel', size='sm')
                            proceed = gr.Button('Download anyway', size='sm', variant='primary')

                        def transfer(approved, progress):
                            close = gr.update(visible=False)
                            try:
                                target, existing = locate()
                                if approved is None:
                                    if target.exists() or target.is_symlink():
                                        existing = target
                                    if existing is not None:
                                        signature = (sd_cpp_downloads.replacement_signature(target)
                                                     if existing == target else None)
                                        message = f'File already present at <code>{escape(str(existing))}</code>.'
                                        if existing == target:
                                            message += ' A verified download will replace this file.'
                                        else:
                                            message += f' Download to <code>{escape(str(target))}</code>.'
                                        return message, (str(target), signature), gr.update(visible=True)
                                    signature = None
                                else:
                                    approved_target, signature = approved
                                    if str(target) != approved_target:
                                        raise sd_cpp.BackendError('The download destination changed. Check the file again.')
                                sd_cpp_downloads.download_one(
                                    asset, target, lambda fraction, name: progress(fraction, desc=name),
                                    replace_signature=signature)
                                return f'Ready · <code>{escape(str(target))}</code>', None, close
                            except sd_cpp.BackendError as error:
                                return escape(str(error)), None, close
                            except (OSError, ValueError, HTTPException) as error:
                                return f'Download could not finish ({type(error).__name__}). Retry or use the direct link.', None, close

                        def start(progress=gr.Progress()):
                            return transfer(None, progress)

                        def confirm(approved, progress=gr.Progress()):
                            if approved is None:
                                return 'Click Download to check the file again.', None, gr.update(visible=False)
                            return transfer(approved, progress)

                        outputs = [status, confirmation, confirm_row]
                        file_download_events.extend((
                            button.click(start, outputs=outputs, queue=True, show_progress=True),
                            proceed.click(confirm, inputs=confirmation, outputs=outputs, queue=True, show_progress=True),
                        ))
                        cancel.click(lambda: ('Download cancelled.', None, gr.update(visible=False)),
                                     outputs=outputs, queue=False, show_progress=False)

                    def add_model_download(backend):
                        with gr.Row():
                            button = gr.Button('Download missing files', size='sm', scale=3)
                            info = gr.Button('i', size='sm', scale=0, min_width=28,
                                             elem_classes='model_info_button')
                        file_status = gr.Markdown(model_file_status(backend, initial_index))
                        message = gr.Markdown('')
                        direct_links = '**Direct downloads**\n\n' + '\n'.join(
                            f'- [{asset.filename}]({asset.url})' for asset in sd_cpp_downloads.CATALOG[backend])
                        if backend == sd_cpp.KREA_TURBO:
                            vision_asset = sd_cpp_downloads.KREA_VISION
                            direct_links += f'\n- [{vision_asset.filename}]({vision_asset.url}) (optional for Image Prompt)'
                        attach_model_info(info, direct_links)
                        model_cards.append(file_status)

                        def download(current_base, z_text, z_decoder, flux_text, flux_decoder,
                                     flux3_text, flux3_decoder, krea_text, krea_decoder, progress=gr.Progress()):
                            current = (z_text, z_decoder, flux_text, flux_decoder, flux3_text, flux3_decoder,
                                       krea_text, krea_decoder)
                            try:
                                transferred = sd_cpp_downloads.download_model(
                                    modules.config, backend,
                                    lambda fraction, name: progress(fraction, desc=name))
                                status = ('Model files are ready.' if transferred
                                          else 'Already installed. No files downloaded.')
                            except sd_cpp.BackendError as error:
                                status = escape(str(error))
                            except (OSError, ValueError, HTTPException) as error:
                                status = f'Download could not finish ({type(error).__name__}). Retry or use the direct links.'
                            index = sd_cpp_split.scan(modules.config)
                            choices, second_choices = base_model_choices(index)
                            valid = {value for value in choices if not value.startswith(sd_cpp_split.HEADING)}
                            if current_base not in valid:
                                names = sd_cpp_split.choices(modules.config, backend, index)[0]
                                current_base = sd_cpp_split.BASE_PREFIX[backend] + names[0] if names else None
                            return [gr.update(choices=choices, value=current_base), status,
                                    *refresh_split_models(index, current), *all_model_statuses(index),
                                    gr.update(choices=second_choices)]

                        model_buttons.append((button, download, message))

                        def locate_model_file(slot):
                            _, installed, path = sd_cpp_downloads.model_file(modules.config, backend, slot)
                            return sd_cpp_downloads.model_target(modules.config, backend, slot), path if installed else None

                        for slot, asset in enumerate(sd_cpp_downloads.CATALOG[backend]):
                            add_file_download(asset, lambda slot=slot: locate_model_file(slot))

                        if backend == sd_cpp.KREA_TURBO:
                            gr.Markdown('Optional for Image Prompt with a separate GGUF encoder. '
                                        '[Krea 2 Turbo style reference LoRA]'
                                        '(https://huggingface.co/ostris/krea2_turbo_style_reference)')
                            add_file_download(sd_cpp_downloads.KREA_VISION, lambda: (
                                sd_cpp_downloads.vision_target(modules.config), sd_cpp_split.find_vision(modules.config)))


                    with gr.Accordion('Model Downloads', open=False):
                        gr.Markdown('FLUX.2 and Z-Image can share Qwen3 4B. FLUX.3 and Krea share Qwen3-VL 4B. '
                                    'The two encoders are different files of almost the same size.')
                        check_models = gr.Button('Check installed model files', size='sm')
                        for backend in sd_cpp_downloads.CATALOG:
                            with gr.Group():
                                gr.Markdown('**' + backend.removesuffix(' (CPP)') + '**')
                                add_model_download(backend)

                        for model_button, handler, model_message in model_buttons:
                            model_button.click(handler, inputs=[base_model, *split_fields],
                                               outputs=[base_model, model_message, *split_fields, *model_cards, finish_model],
                                               queue=True, show_progress=True)
                        check_models.click(rescan_models, inputs=split_fields,
                                           outputs=[base_model, *split_fields, *model_cards, finish_model], queue=False)
                        refresh_inputs = split_fields
                        refresh_outputs.extend([*split_fields, *model_cards, finish_model])
                        refresh_files.click(refresh_files_clicked, refresh_inputs, refresh_outputs,
                                            queue=False, show_progress=False).then(
                            split_lora_updates, adapter_fields, adapter_fields, queue=False, show_progress=False)

                        with gr.Accordion('FLUX.3 Image Klein · AtomicChat Text Encoders', open=False):
                            gr.Markdown('Optional **Qwen3-VL 4B Instruct Uncensored** variants. Choose one '
                                        'and select it under **Models → Model Settings → Qwen3-VL 4B**. '
                                        'The original encoder stays available. These files contain no image model.')
                            for variant, encoder in sd_cpp_downloads.ATOMICCHAT_ENCODERS.items():
                                with gr.Group():
                                    add_file_download(encoder, lambda asset=encoder:
                                                      sd_cpp_downloads.encoder_location(modules.config, asset),
                                                      variant)

                        with gr.Accordion('SDXL and SD 1.5 Checkpoints', open=True):
                            gr.Markdown('Each checkpoint includes its text encoder and VAE. '
                                        'Choose an installed checkpoint under **Base Model**.')
                            for family, entries in sd_cpp_downloads.CHECKPOINTS.items():
                                gr.Markdown('**SDXL**' if family == 'SDXL' else '**SD 1.5**')
                                for title, asset in entries:
                                    add_file_download(asset, lambda family=family, asset=asset:
                                                      sd_cpp_downloads.checkpoint_location(modules.config, family, asset),
                                                      title)

                        with gr.Accordion('SDXL and SD 1.5 Edit References', open=False):
                            gr.Markdown('For CPP masked edits, install the shared CLIP Vision encoder '
                                        'and the IP-Adapter Plus weights for your checkpoint family.')
                            for folder, filename, asset in sd_cpp_downloads.SD_REFERENCE_FILES:
                                add_file_download(asset, lambda folder=folder, filename=filename:
                                                  sd_cpp_downloads.reference_asset_location(modules.config, folder, filename),
                                                  filename=filename)

                        with gr.Accordion('ControlNet', open=False):
                            gr.Markdown('Use PyraCanny for edges or Control Map for prepared inputs. '
                                        'SDXL and SD 1.5 use OpenPose maps. Z-Image Union also accepts depth maps.')
                            control_titles = {
                                'sdxl-canny': 'SDXL Canny', 'sdxl-pose': 'SDXL OpenPose',
                                'sd1-canny': 'SD 1.5 Canny', 'sd1-pose': 'SD 1.5 OpenPose',
                                'z-image': 'Z-Image Turbo Union Lite',
                            }
                            for key, (filename, asset) in sd_cpp_downloads.CONTROL_FILES.items():
                                add_file_download(asset, lambda key=key: sd_cpp_downloads.control_location(modules.config, key),
                                                  control_titles[key], filename)

                        with gr.Accordion('SeedVR2 Restore', open=False):
                            gr.Markdown('Install both files for **Upscale (SeedVR2 Restore 2x)**.')
                            for slot, asset in enumerate(sd_cpp_downloads.SEEDVR_FILES):
                                add_file_download(asset, lambda slot=slot: sd_cpp_downloads.seedvr_location(modules.config, slot))

                        with gr.Group():
                            gr.Markdown('**Fooocus Upscaler** · Fast Upscale for all local models')

                            def locate_upscaler():
                                path = sd_cpp_downloads.upscaler_target(modules.config)
                                return path, path if sd_cpp_downloads.verified(path, sd_cpp_downloads.FOOOCUS_UPSCALER) else None

                            add_file_download(sd_cpp_downloads.FOOOCUS_UPSCALER, locate_upscaler)

                        with gr.Accordion('Community Models and LoRAs', open=False):
                            gr.Markdown('Optional third-party weights. Install the matching base model and '
                                        'components before generating. The information buttons include model cards.')

                            def locate_community(entry):
                                target = sd_cpp_downloads.community_paths(modules.config, entry)[0]
                                path, installed = sd_cpp_downloads.community_file(modules.config, entry)
                                return target, path if installed else None

                            for entry in sd_cpp_downloads.COMMUNITY:
                                with gr.Group():
                                    family = entry.backend.removesuffix(' (CPP)')
                                    gr.Markdown(f'{family} · {entry.description}')
                                    add_file_download(entry.file, lambda entry=entry: locate_community(entry),
                                                      entry.title, entry.filename)

                        for event in file_download_events:
                            event.then(refresh_files_clicked, refresh_inputs, refresh_outputs,
                                       queue=False, show_progress=False).then(
                                split_lora_updates, adapter_fields, adapter_fields, queue=False, show_progress=False)

                    with gr.Accordion('Fooocus Advanced Legacy', open=False):
                        gr.Markdown('Install the verified Fooocus Advanced 0.9.4 engine for local SDXL and SD 1.5.')
                        legacy_button = gr.Button('Verify local engine' if local_classic else 'Install Legacy engine',
                                                  size='sm', visible=not legacy_installed)
                        legacy_status = gr.Markdown('Ready. Select Fooocus Advanced 0.9.4 under Models.'
                                                    if legacy_installed else 'Optional source download from GitHub (~4.7 MB).')

                        def install_legacy():
                            try:
                                classic_source.sources(classic_source.cache_dir(), local_classic, download=True)
                            except (OSError, ValueError) as error:
                                return gr.update(), gr.update(), f'Could not install Legacy. {escape(str(error))}'
                            return (gr.update(choices=[*standard_backends, sd_cpp.ADVANCED]),
                                    gr.update(visible=False),
                                    'Ready. Select Fooocus Advanced 0.9.4 under Models.')

                        legacy_button.click(install_legacy, outputs=[renderer, legacy_button, legacy_status],
                                            queue=True, show_progress=True)

                    with gr.Accordion('fal.ai LoRA Converter', open=False):
                        gr.Markdown('fal.ai trainer LoRAs (Krea 2, FLUX 2, ...) use `base_model.model.*` PEFT '
                                    'keys the local engine cannot map (`LoRA has no diffusion or '
                                    'text-encoder targets`). Convert writes a `(sd-cpp)` copy with native '
                                    '`diffusion_model.*` names beside the original. Existing files are never replaced.')
                        fal_convert_choice = gr.Dropdown(label='LoRA in models/loras (FLUX.2 / FLUX.3 / Z-Image / Krea 2 Turbo)',
                                                         choices=sd_cpp_lora_convert.split_lora_files(modules.config))
                        fal_convert_button = gr.Button('Convert for sd.cpp', size='sm')
                        fal_convert_status = gr.Markdown('Choose a fal.ai LoRA and click Convert for sd.cpp.')

                        def refresh_converter(current):
                            names = sd_cpp_lora_convert.split_lora_files(modules.config)
                            return gr.update(choices=names, value=current if current in names else None)

                        refresh_files.click(refresh_converter, fal_convert_choice, fal_convert_choice,
                                            queue=False, show_progress=False)
                        for event in file_download_events:
                            event.then(refresh_converter, fal_convert_choice, fal_convert_choice,
                                       queue=False, show_progress=False)

                        def convert_fal_lora_clicked(name):
                            if not name:
                                return gr.update(), 'Select a LoRA first.'
                            try:
                                source = sd_cpp_lora_convert.resolve(modules.config, name)
                                target = source.with_name(source.stem + sd_cpp_lora_convert.SDCPP_SUFFIX
                                                          + source.suffix)
                                report = sd_cpp_lora_convert.convert(source, target)
                            except FileExistsError:
                                return gr.update(), 'The converted file already exists. Nothing was overwritten.'
                            except (OSError, ValueError, ImportError) as error:
                                return gr.update(), escape(f'Conversion failed. {error}')
                            if not report['mapped']:
                                return gr.update(), 'No fal.ai PEFT keys found. No copy was created.'
                            status = (f'Created <code>{escape(target.name)}</code>. Renamed {report["mapped"]} keys, '
                                      f'including {report["layerwise"]} text fusion keys. '
                                      f'Left {len(report["unmapped"])} other keys unchanged. '
                                      'Select the converted file under Models > LoRAs.')
                            return refresh_converter(name), status

                        fal_convert_button.click(
                            convert_fal_lora_clicked,
                            [fal_convert_choice], [fal_convert_choice, fal_convert_status],
                            queue=True, show_progress=True).then(
                            refresh_files_clicked, refresh_inputs, refresh_outputs,
                            queue=False, show_progress=False).then(
                            split_lora_updates, adapter_fields, adapter_fields,
                            queue=False, show_progress=False)

            with gr.Tab(label='Audio'):
                play_notification = gr.Checkbox(label='Play notification after rendering', value=False)
                notification_file = 'notification.mp3'
                if os.path.exists(notification_file):
                    notification = gr.State(value=notification_file)
                    notification_input = gr.Audio(label='Notification', interactive=True, elem_id='audio_notification', visible=False, show_edit_button=False)

                    def play_notification_checked(r, notification):
                        return gr.update(visible=r, value=notification if r else None)

                    def notification_input_changed(notification_input, notification):
                        if notification_input:
                            notification = notification_input
                        return notification

                    play_notification.change(fn=play_notification_checked, inputs=[play_notification, notification], outputs=[notification_input], queue=False)
                    notification_input.change(fn=notification_input_changed, inputs=[notification_input, notification], outputs=[notification], queue=False)

        state_is_generating = gr.State(False)

        load_data_outputs = [advanced_checkbox, image_number, prompt, negative_prompt, style_selections,
                             performance_selection, overwrite_step, overwrite_switch, aspect_ratios_selection,
                             overwrite_width, overwrite_height, guidance_scale, sharpness, guidance_mode,
                             pag_scale, deep_cache_profile, tomesd_profile, adm_scaler_positive,
                             adm_scaler_negative, adm_scaler_end, refiner_swap_method, adaptive_cfg, clip_skip,
                             base_model, refiner_model, refiner_switch, sampler_name, scheduler_name, vae_name,
                             seed_random, image_seed, inpaint_engine, inpaint_engine_state,
                             inpaint_mode] + enhance_inpaint_mode_ctrls + [generate_button,
                             load_parameter_button] + freeu_ctrls + lora_ctrls + [
                                 api_provider, api_model, api_refine_strength, api_enhance_prompt,
                                 api_creativity, composition_data]
        sampling_inputs = []
        if args_manager.args.sd_cpp:
            sampling_inputs = [sampler_name, scheduler_name, sampling_history]
            load_data_outputs += [*split_fields, *z_loras, *flux_loras, *flux3_loras, *krea_loras,
                                  finish_method, finish_model, finish_strength, finish_steps, finish_keep,
                                  cpp_ucache, cpp_tiled_vae, renderer, sampling_history]

        def load_recipe(raw_metadata, is_generating, current_inpaint_mode, *sampling, metadata_scheme=None):
            values = modules.meta_parser.load_parameter_button_click(
                raw_metadata, is_generating, current_inpaint_mode, cpp=bool(args_manager.args.sd_cpp),
                metadata_scheme=metadata_scheme)
            if sampling:
                sampler, scheduler, history = sampling
                backend = values[load_data_outputs.index(renderer)]
                if backend == sd_cpp.SD_CPP:
                    i, j = load_data_outputs.index(sampler_name), load_data_outputs.index(scheduler_name)
                    values[i], values[j], _, _, history = change_sampling_backend(
                        backend, sampler, scheduler, history, recipe=(values[i], values[j]))
                    for control in (cpp_ucache, cpp_tiled_vae):
                        index = load_data_outputs.index(control)
                        values[index] = gr.update(visible=True, value=values[index])
                values.append(history)
            return values

        for dimension_control in (aspect_ratios_selection, overwrite_width, overwrite_height):
            dimension_control.change(fn=None, inputs=[aspect_ratios_selection, overwrite_width, overwrite_height],
                                     outputs=[], queue=False,
                                     _js='(ratio, w, h) => { window.fooocusComposition.dimensions(ratio, w, h); return []; }')
        shared.gradio_root.load(fn=None, inputs=[aspect_ratios_selection, overwrite_width, overwrite_height],
                                outputs=[], queue=False,
                                _js='(ratio, w, h) => { window.fooocusComposition.dimensions(ratio, w, h); return []; }')

        if not args_manager.args.disable_preset_selection:
            def preset_selection_change(preset, is_generating, inpaint_mode, *sampling):
                preset_content = modules.config.try_get_preset_content(preset) if preset != 'initial' else {}
                preset_prepared = modules.meta_parser.parse_meta_from_preset(preset_content)

                default_model = preset_prepared.get('base_model')
                previous_default_models = preset_prepared.get('previous_default_models', [])
                checkpoint_downloads = preset_prepared.get('checkpoint_downloads', {})
                embeddings_downloads = preset_prepared.get('embeddings_downloads', {})
                lora_downloads = preset_prepared.get('lora_downloads', {})
                vae_downloads = preset_prepared.get('vae_downloads', {})

                preset_prepared['base_model'], preset_prepared['checkpoint_downloads'] = launch.download_models(
                    default_model, previous_default_models, checkpoint_downloads, embeddings_downloads, lora_downloads,
                    vae_downloads)

                if 'prompt' in preset_prepared and preset_prepared.get('prompt') == '':
                    del preset_prepared['prompt']

                return load_recipe(json.dumps(preset_prepared), is_generating, inpaint_mode, *sampling)


            def inpaint_engine_state_change(inpaint_engine_version, *args):
                if inpaint_engine_version == 'empty':
                    inpaint_engine_version = modules.config.default_inpaint_engine_version

                result = []
                for inpaint_mode in args:
                    if inpaint_mode != modules.flags.inpaint_option_detail:
                        result.append(gr.update(value=inpaint_engine_version))
                    else:
                        result.append(gr.update())

                return result

            preset_selection.change(preset_selection_change, inputs=[preset_selection, state_is_generating, inpaint_mode, *sampling_inputs], outputs=load_data_outputs, queue=False, show_progress=True) \
                .then(fn=lambda value: None, inputs=composition_data, outputs=[], queue=False,
                      _js='(value) => { window.fooocusComposition.load(value, true); return [value]; }') \
                .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
                .then(lambda: None, _js='()=>{refresh_style_localization();}') \
                .then(base_model_changed,
                      inputs=[base_model, refiner_model, aspect_ratios_selection, performance_selection],
                      outputs=model_dependent_outputs,
                      queue=False, show_progress=False) \
                .then(inpaint_engine_state_change, inputs=[inpaint_engine_state] + enhance_inpaint_mode_ctrls, outputs=enhance_inpaint_engine_ctrls, queue=False, show_progress=False)

        def performance_selection_changed(performance, base_name):
            restricted = flags.Performance.has_restricted_features(performance)
            family = model_families.detect_model_family(
                base_name,
                modules.config.paths_checkpoints,
            )
            refiner_available = not restricted and family != model_families.FAMILY_SD1
            updates = [gr.update(interactive=not restricted)] * 15
            updates[5] = gr.update(interactive=refiner_available)
            updates[6] = gr.update(interactive=refiner_available)
            return updates + [
                gr.update(visible=not restricted),
                gr.update(value=restricted),
            ]

        performance_selection.change(
            performance_selection_changed,
            inputs=[performance_selection, base_model],
            outputs=[
                guidance_scale, sharpness, adm_scaler_end, adm_scaler_positive,
                adm_scaler_negative, refiner_switch, refiner_model, sampler_name,
                scheduler_name, adaptive_cfg, refiner_swap_method, guidance_mode,
                pag_scale, deep_cache_profile, tomesd_profile,
                negative_prompt, disable_intermediate_results,
            ],
            queue=False,
            show_progress=False,
        )

        output_format.input(lambda x: gr.update(output_format=x), inputs=output_format)

        advanced_checkbox.change(lambda x: gr.update(visible=x), advanced_checkbox, advanced_column,
                                 queue=False, show_progress=False) \
            .then(fn=lambda: None, _js='refresh_grid_delayed', queue=False, show_progress=False)

        inpaint_mode.change(inpaint_mode_change, inputs=[inpaint_mode, inpaint_engine_state], outputs=[
            inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts,
            inpaint_disable_initial_latent, inpaint_engine,
            inpaint_strength, inpaint_respective_field
        ], show_progress=False, queue=False)

        # load configured default_inpaint_method
        default_inpaint_ctrls = [inpaint_mode, inpaint_disable_initial_latent, inpaint_engine, inpaint_strength, inpaint_respective_field]
        for mode, disable_initial_latent, engine, strength, respective_field in [default_inpaint_ctrls] + enhance_inpaint_update_ctrls:
            shared.gradio_root.load(inpaint_mode_change, inputs=[mode, inpaint_engine_state], outputs=[
                inpaint_additional_prompt, outpaint_selections, example_inpaint_prompts, disable_initial_latent,
                engine, strength, respective_field
            ], show_progress=False, queue=False)

        generate_mask_button.click(fn=generate_mask,
                                   inputs=[inpaint_input_image, inpaint_mask_model, inpaint_mask_cloth_category,
                                           inpaint_mask_dino_prompt_text, inpaint_mask_sam_model,
                                           inpaint_mask_box_threshold, inpaint_mask_text_threshold,
                                           inpaint_mask_sam_max_detections, dino_erode_or_dilate, debugging_dino],
                                   outputs=inpaint_mask_image, show_progress=True, queue=True)

        def maximum_sampling_steps(base, sampler, scheduler):
            family, _ = sd_cpp_split.base_selection(base)
            if not family and scheduler == 'turbo':
                return 10 - int(sampler == 'dpm_2')
            return flags.MAX_SAMPLING_STEPS

        step_limit_inputs = [base_model, sampler_name, scheduler_name]
        maximum_steps_button.click(maximum_sampling_steps, inputs=step_limit_inputs, outputs=overwrite_step,
                                   queue=False, show_progress=False)

        def step_limit_label(base, sampler, scheduler):
            return f'Maximum ({maximum_sampling_steps(base, sampler, scheduler)})'

        shared.gradio_root.load(step_limit_label, inputs=step_limit_inputs, outputs=maximum_steps_button,
                                queue=False, show_progress=False)
        for control in step_limit_inputs:
            control.change(step_limit_label, inputs=step_limit_inputs, outputs=maximum_steps_button,
                           queue=False, show_progress=False)

        ctrls = [currentTask, generate_image_grid]
        ctrls += [
            prompt, negative_prompt, translate_prompts, style_selections,
            performance_selection, aspect_ratios_selection, image_number, output_format, image_seed,
            read_wildcards_in_order, sharpness, guidance_scale, guidance_mode, pag_scale,
            deep_cache_profile, tomesd_profile
        ]

        ctrls += [
            base_model, refiner_model, refiner_switch,
            api_provider, api_model, fal_api_key, replicate_api_key,
            api_refine_strength, api_enhance_prompt, api_creativity, api_do_not_store
        ] + lora_ctrls
        ctrls += [input_image_checkbox, current_tab]
        ctrls += [uov_method, uov_input_image]
        ctrls += [outpaint_selections, inpaint_input_image, inpaint_additional_prompt, inpaint_mask_image]
        ctrls += [disable_preview, disable_intermediate_results, disable_seed_increment, black_out_nsfw]
        ctrls += [adm_scaler_positive, adm_scaler_negative, adm_scaler_end, adaptive_cfg, clip_skip]
        ctrls += [sampler_name, scheduler_name, vae_name]
        ctrls += [overwrite_step, overwrite_switch, overwrite_width, overwrite_height, overwrite_vary_strength]
        ctrls += [overwrite_upscale_strength, mixing_image_prompt_and_vary_upscale, mixing_image_prompt_and_inpaint]
        ctrls += [debugging_cn_preprocessor, skipping_cn_preprocessor, canny_low_threshold, canny_high_threshold]
        ctrls += [refiner_swap_method, controlnet_softness]
        ctrls += freeu_ctrls
        ctrls += inpaint_ctrls

        if not args_manager.args.disable_image_log:
            ctrls += [save_final_enhanced_image_only]

        if not args_manager.args.disable_metadata:
            ctrls += [save_metadata_to_images, metadata_scheme]

        ctrls += ip_ctrls
        ctrls += [debugging_dino, dino_erode_or_dilate, debugging_enhance_masks_checkbox,
                  enhance_input_image, enhance_checkbox, enhance_uov_method, enhance_uov_processing_order,
                  enhance_uov_prompt_type]
        if args_manager.args.sd_cpp:
            ctrls += [renderer, cpp_ucache, cpp_tiled_vae, z_encoder, z_vae, flux_encoder, flux_vae,
                      flux3_encoder, flux3_vae, krea_encoder, krea_vae]
            ctrls += z_loras + flux_loras + flux3_loras + krea_loras
            ctrls += [finish_method, finish_model, finish_strength, finish_steps, finish_keep]
        # The composition editor updates the last input immediately before submission.
        ctrls += enhance_ctrls
        ctrls += [composition_data]

        def parse_meta(raw_prompt_txt, is_generating):
            loaded_json = None
            if is_json(raw_prompt_txt):
                loaded_json = json.loads(raw_prompt_txt)

            if loaded_json is None:
                if is_generating:
                    return gr.update(), gr.update(), gr.update()
                else:
                    return gr.update(), gr.update(visible=True), gr.update(visible=False)

            return json.dumps(loaded_json), gr.update(visible=False), gr.update(visible=True)

        prompt.input(parse_meta, inputs=[prompt, state_is_generating], outputs=[prompt, generate_button, load_parameter_button], queue=False, show_progress=False)

        load_parameter_button.click(
            load_recipe,
            inputs=[prompt, state_is_generating, inpaint_mode, *sampling_inputs],
            outputs=load_data_outputs,
            queue=True,
            show_progress=False,
        ).then(fn=lambda value: None, inputs=composition_data, outputs=[], queue=False,
               _js='(value) => { window.fooocusComposition.load(value, true); return [value]; }').then(
            base_model_changed,
            inputs=[base_model, refiner_model, aspect_ratios_selection, performance_selection],
            outputs=model_dependent_outputs,
            queue=False,
            show_progress=False,
        )

        def trigger_metadata_import(file, state_is_generating, current_inpaint_mode, *sampling):
            parameters, metadata_scheme = modules.meta_parser.read_info_from_image(file)
            if parameters is None:
                gr.Warning('No generation metadata found in this image.')
                unchanged = [gr.update() for _ in load_data_outputs]
                if sampling:
                    unchanged[-1] = sampling[-1]
                return unchanged
            return load_recipe(parameters, state_is_generating, current_inpaint_mode, *sampling,
                               metadata_scheme=metadata_scheme)

        metadata_import_button.click(trigger_metadata_import, inputs=[metadata_input_image, state_is_generating, inpaint_mode, *sampling_inputs],
                                     outputs=load_data_outputs, queue=True, show_progress=True) \
            .then(fn=lambda value: None, inputs=composition_data, outputs=[], queue=False,
                  _js='(value) => { window.fooocusComposition.load(value, true); return [value]; }') \
            .then(style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
            .then(base_model_changed,
                  inputs=[base_model, refiner_model, aspect_ratios_selection, performance_selection],
                  outputs=model_dependent_outputs,
                  queue=False, show_progress=False)

        generate_button.click(lambda: (gr.update(visible=True, interactive=True), gr.update(visible=True, interactive=True), gr.update(visible=False, interactive=False), [], True),
                              outputs=[stop_button, skip_button, generate_button, gallery, state_is_generating],
                              _js='() => { window.fooocusComposition.generating(true); return []; }') \
            .then(fn=refresh_seed, inputs=[seed_random, image_seed], outputs=image_seed) \
            .then(fn=get_task, inputs=ctrls, outputs=currentTask,
                  _js=f'(...args) => window.fooocusComposition.submit(args, {len(ctrls)})') \
            .then(fn=generate_clicked, inputs=currentTask, outputs=[progress_html, progress_window, progress_gallery, gallery]) \
            .then(lambda: (gr.update(visible=True, interactive=True), gr.update(visible=False, interactive=False), gr.update(visible=False, interactive=False), False),
                  outputs=[generate_button, stop_button, skip_button, state_is_generating],
                  _js='() => { window.fooocusComposition.generating(false); return []; }') \
            .then(fn=update_history_link, outputs=history_link) \
            .then(fn=lambda: None, _js='playNotification').then(fn=lambda: None, _js='refresh_grid_delayed')

        reset_button.click(lambda: [worker.AsyncTask(args=[]), False, gr.update(visible=True, interactive=True)] +
                                   [gr.update(visible=False)] * 6 +
                                   [gr.update(visible=True, value=[])],
                           outputs=[currentTask, state_is_generating, generate_button,
                                    reset_button, stop_button, skip_button,
                                    progress_html, progress_window, progress_gallery, gallery],
                           queue=False)

        def trigger_describe(modes, img, apply_styles):
            describe_prompts = []
            styles = set()

            if flags.describe_type_photo in modes:
                from extras.interrogate import default_interrogator as default_interrogator_photo
                describe_prompts.append(default_interrogator_photo(img))
                styles.update(["Fooocus V2", "Fooocus Enhance", "Fooocus Sharp"])

            if flags.describe_type_anime in modes:
                from extras.wd14tagger import default_interrogator as default_interrogator_anime
                describe_prompts.append(default_interrogator_anime(img))
                styles.update(["Fooocus V2", "Fooocus Masterpiece"])

            if len(styles) == 0 or not apply_styles:
                styles = gr.update()
            else:
                styles = list(styles)

            if len(describe_prompts) == 0:
                describe_prompt = gr.update()
            else:
                describe_prompt = ', '.join(describe_prompts)

            return describe_prompt, styles

        describe_btn.click(trigger_describe, inputs=[describe_methods, describe_input_image, describe_apply_styles],
                           outputs=[prompt, style_selections], show_progress=True, queue=True) \
            .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
            .then(lambda: None, _js='()=>{refresh_style_localization();}')

        if args_manager.args.enable_auto_describe_image:
            def trigger_auto_describe(mode, img, prompt, apply_styles):
                # keep prompt if not empty
                if prompt == '':
                    return trigger_describe(mode, img, apply_styles)
                return gr.update(), gr.update()

            uov_input_image.upload(trigger_auto_describe, inputs=[describe_methods, uov_input_image, prompt, describe_apply_styles],
                                   outputs=[prompt, style_selections], show_progress=True, queue=True) \
                .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
                .then(lambda: None, _js='()=>{refresh_style_localization();}')

            enhance_input_image.upload(lambda: gr.update(value=True), outputs=enhance_checkbox, queue=False, show_progress=False) \
                .then(trigger_auto_describe, inputs=[describe_methods, enhance_input_image, prompt, describe_apply_styles],
                      outputs=[prompt, style_selections], show_progress=True, queue=True) \
                .then(fn=style_sorter.sort_styles, inputs=style_selections, outputs=style_selections, queue=False, show_progress=False) \
                .then(lambda: None, _js='()=>{refresh_style_localization();}')

def dump_default_english_config():
    from modules.localization import dump_english_config
    dump_english_config(grh.all_components)


# dump_default_english_config()

shared.gradio_root.launch(
    inbrowser=args_manager.args.in_browser,
    server_name=args_manager.args.listen,
    server_port=args_manager.args.port,
    share=args_manager.args.share,
    auth=check_auth if (args_manager.args.share or args_manager.args.listen) and auth_enabled else None,
    allowed_paths=[modules.config.path_outputs],
    blocked_paths=[constants.AUTH_FILENAME]
)
