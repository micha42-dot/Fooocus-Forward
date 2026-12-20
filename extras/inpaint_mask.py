import numpy as np


class SAMOptions:
    def __init__(self,
                 # GroundingDINO
                 dino_prompt: str = '',
                 dino_box_threshold=0.3,
                 dino_text_threshold=0.25,
                 dino_erode_or_dilate=0,
                 dino_debug=False,

                 # SAM
                 max_detections=2,
                 model_type='vit_b'
                 ):
        self.dino_prompt = dino_prompt
        self.dino_box_threshold = dino_box_threshold
        self.dino_text_threshold = dino_text_threshold
        self.dino_erode_or_dilate = dino_erode_or_dilate
        self.dino_debug = dino_debug
        self.max_detections = max_detections
        self.model_type = model_type


def generate_mask_from_image(image: np.ndarray, mask_model: str = 'sam', extras=None,
                             sam_options: SAMOptions | None = None, return_instances=False):
    """Return the union mask and counts, optionally followed by individual object masks."""
    dino_detection_count = 0
    sam_detection_count = 0
    sam_detection_on_mask_count = 0
    instance_masks = []

    def result(mask):
        values = (mask, dino_detection_count, sam_detection_count, sam_detection_on_mask_count)
        return (*values, instance_masks) if return_instances else values

    if image is None:
        return result(None)

    if extras is None:
        extras = {}

    if isinstance(image, dict) and 'image' in image:
        image = image['image']

    if sam_options is None:
        sam_options = SAMOptions()

    if mask_model == 'sam3':
        try:
            from extras.sam3_client import generate_sam3_mask
            return generate_sam3_mask(
                image=image,
                prompt=sam_options.dino_prompt,
                confidence_threshold=sam_options.dino_box_threshold,
                max_detections=sam_options.max_detections,
                return_instances=return_instances,
            )
        except Exception as error:
            print(f'[SAM 3] {error}')
            print('[SAM 3] Falling back to GroundingDINO + SAM.')
            mask_model = 'sam'

    if mask_model != 'sam':
        from rembg import remove, new_session

        mask = remove(
            image,
            session=new_session(mask_model, **extras),
            only_mask=True,
            **extras
        )

        return result(mask)

    from extras.GroundingDINO.util.inference import default_groundingdino

    _, boxes, logits, _ = default_groundingdino(
        image=image,
        caption=sam_options.dino_prompt,
        box_threshold=sam_options.dino_box_threshold,
        text_threshold=sam_options.dino_text_threshold
    )

    H, W = image.shape[:2]
    dino_detection_count = boxes.size(0)
    if not dino_detection_count:
        return result(np.zeros((H, W, 3), dtype=np.uint8))

    import torch
    boxes = boxes * torch.Tensor([W, H, W, H])
    boxes[:, :2] = boxes[:, :2] - boxes[:, 2:] / 2
    boxes[:, 2:] = boxes[:, 2:] + boxes[:, :2]
    if sam_options.dino_erode_or_dilate != 0:
        boxes[:, :2] -= sam_options.dino_erode_or_dilate
        boxes[:, 2:] += sam_options.dino_erode_or_dilate

    if sam_options.dino_debug:
        from PIL import ImageDraw, Image
        debug_dino_image = Image.new("RGB", (W, H), color="black")
        draw = ImageDraw.Draw(debug_dino_image)
        for box in boxes.numpy():
            draw.rectangle(box.tolist(), fill="white")
        return result(np.array(debug_dino_image))

    # Only segment boxes that will contribute to the output. Preserve the
    # total detection count reported to the UI and the original box order.
    from modules.config import download_sam_model
    from extras.sam.predictor import SamPredictor
    from segment_anything import sam_model_registry

    sam_checkpoint = download_sam_model(sam_options.model_type)
    sam = sam_model_registry[sam_options.model_type](checkpoint=sam_checkpoint)
    sam_predictor = SamPredictor(sam)
    sam_predictor.set_image(image)
    limit = sam_options.max_detections
    if limit > 0:
        boxes = boxes[:int(limit)]
    transformed_boxes = sam_predictor.transform.apply_boxes_torch(boxes, image.shape[:2])
    masks, _, _ = sam_predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )

    from segment_anything.utils.amg import remove_small_regions

    # SAM emits one mask per box. Merge on the CPU directly after removing
    # holes, without a second full stack or a round trip through torch.
    sam_detection_count = len(masks)
    union = np.zeros((H, W), dtype=bool)
    for mask in masks[:len(logits)].to('cpu').numpy():
        cleaned, _ = remove_small_regions(mask[0], 400, mode="holes")
        np.logical_or(union, cleaned, out=union)
        if return_instances:
            instance_masks.append(cleaned.astype(np.uint8) * 255)
        sam_detection_on_mask_count += 1

    mask_image = np.empty((H, W, 3), dtype=np.uint8)
    mask_image[:] = (union.astype(np.uint8) * 255)[:, :, None]
    return result(mask_image)
