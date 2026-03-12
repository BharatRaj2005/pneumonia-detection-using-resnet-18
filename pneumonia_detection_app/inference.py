import torch
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import transforms
from PIL import Image


def _build_transform(input_size=(224, 224)):
    return transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def _to_rgb_array(image):
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))

    image_array = np.asarray(image)
    if image_array.ndim == 2:
        return cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
    if image_array.shape[2] == 4:
        return cv2.cvtColor(image_array, cv2.COLOR_RGBA2RGB)
    return image_array


def _resolve_target_layer(model):
    if hasattr(model, "layer4") and len(model.layer4) > 0:
        final_block = model.layer4[-1]
        if hasattr(final_block, "conv2"):
            return final_block.conv2
        return final_block

    conv_layers = [module for module in model.modules() if isinstance(module, torch.nn.Conv2d)]
    if not conv_layers:
        raise ValueError("No convolutional layer found for Grad-CAM generation.")
    return conv_layers[-1]


def _normalize_heatmap(heatmap):
    heatmap = np.asarray(heatmap, dtype=np.float32)
    max_value = float(heatmap.max())
    min_value = float(heatmap.min())
    if max_value > min_value:
        return (heatmap - min_value) / (max_value - min_value)
    return np.zeros_like(heatmap, dtype=np.float32)


def _largest_component_mask(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.uint8(labels == largest_label) * 255


def create_chest_roi_mask(image):
    """Create a heuristic chest ROI mask to suppress border/background activations."""
    image_rgb = _to_rgb_array(image)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 0)

    _, body_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    body_mask = _largest_component_mask(body_mask)

    kernel = np.ones((9, 9), np.uint8)
    body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    height, width = gray.shape
    ellipse_mask = np.zeros_like(body_mask)
    center = (width // 2, int(height * 0.48))
    axes = (int(width * 0.28), int(height * 0.38))
    cv2.ellipse(ellipse_mask, center, axes, 0, 0, 360, 255, -1)

    rect_mask = np.zeros_like(body_mask)
    left = int(width * 0.18)
    right = int(width * 0.82)
    top = int(height * 0.10)
    bottom = int(height * 0.88)
    cv2.rectangle(rect_mask, (left, top), (right, bottom), 255, -1)

    roi_mask = cv2.bitwise_and(body_mask, ellipse_mask)
    roi_mask = cv2.bitwise_and(roi_mask, rect_mask)
    roi_mask = cv2.GaussianBlur(roi_mask, (0, 0), sigmaX=11, sigmaY=11)

    return roi_mask.astype(np.float32) / 255.0


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer or _resolve_target_layer(model)
        self.gradients = None
        self.activations = None
        self.handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inputs, output):
            self.activations = output.detach()
            output.register_hook(self._save_gradient)

        self.handles.append(self.target_layer.register_forward_hook(forward_hook))

    def _save_gradient(self, gradient):
        self.gradients = gradient.detach()

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

def predict_image(model, image, device):
    """Make a prediction for a single image."""
    transform = _build_transform()
    
    # Transform image
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Get prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        probability, predicted = torch.max(probabilities, 1)
    
    # Convert to Python types
    prediction = "Normal" if predicted.item() == 0 else "Pneumonia"
    probability = probability.item() * 100
    
    return {
        "prediction": prediction,
        "probability": probability,
        "class_idx": predicted.item()
    }

def generate_gradcam(model, image, device, target_class=None):
    """Generate Grad-CAM artifacts for an image."""
    grad_cam = GradCAM(model)
    model.eval()

    original_image = _to_rgb_array(image)
    original_height, original_width = original_image.shape[:2]
    transform = _build_transform()
    image_tensor = transform(image).unsqueeze(0).to(device)

    output = model(image_tensor)
    probabilities = F.softmax(output, dim=1)
    predicted_class = int(output.argmax(dim=1).item())
    target_class = predicted_class if target_class is None else int(target_class)

    model.zero_grad(set_to_none=True)
    output[0, target_class].backward()

    gradients = grad_cam.gradients
    activations = grad_cam.activations
    grad_cam.remove_hooks()

    if gradients is None or activations is None:
        raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1).squeeze(0)
    cam = F.relu(cam)
    cam = cam.detach().cpu().numpy()
    cam = cv2.resize(cam, (original_width, original_height), interpolation=cv2.INTER_CUBIC)

    heatmap = _normalize_heatmap(cam)
    roi_mask = create_chest_roi_mask(original_image)
    heatmap = _normalize_heatmap(heatmap * roi_mask)

    overlay = overlay_gradcam(original_image, heatmap)
    highlighted_regions, infection_mask = highlight_infected_regions(original_image, heatmap, roi_mask=roi_mask)

    return {
        "heatmap": heatmap,
        "overlay": overlay,
        "highlighted_regions": highlighted_regions,
        "mask": infection_mask,
        "class_idx": predicted_class,
        "confidence": float(probabilities[0, predicted_class].item() * 100)
    }

def overlay_gradcam(image, heatmap, alpha=0.4):
    """Overlay Grad-CAM heatmap on the original image."""
    image_rgb = _to_rgb_array(image)
    normalized_heatmap = np.clip(heatmap, 0, 1)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * normalized_heatmap), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_rgb, 1 - alpha, heatmap_colored, alpha, 0)


def highlight_infected_regions(image, heatmap, threshold=None, roi_mask=None):
    """Highlight the most activated Grad-CAM regions with outlines and a binary mask."""
    image_rgb = _to_rgb_array(image)
    normalized_heatmap = np.clip(heatmap, 0, 1)

    if roi_mask is not None:
        normalized_heatmap = normalized_heatmap * np.clip(roi_mask, 0, 1)

    if threshold is None:
        positive_values = normalized_heatmap[normalized_heatmap > 0]
        if positive_values.size:
            threshold = max(0.45, float(np.percentile(positive_values, 85)))
        else:
            threshold = 1.0

    mask = np.uint8(normalized_heatmap >= threshold) * 255

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

    highlighted = image_rgb.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(highlighted, contours, -1, (255, 80, 80), 2)

        tinted = highlighted.copy()
        tinted[mask > 0] = [255, 120, 120]
        highlighted = cv2.addWeighted(highlighted, 0.7, tinted, 0.3, 0)

    return highlighted, mask