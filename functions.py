from PIL import Image
import torch
from transformers import BlipForConditionalGeneration, BlipProcessor,DetrImageProcessor, DetrForObjectDetection

 
def image_caption(image_path): 
    device = "cpu"
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

    image = Image.open(image_path).convert('RGB')

    inputs = processor(image,return_tensors="pt").to(device) 

    out = model.generate(**inputs,max_new_tokens=20)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption 


def object_detection(image_path):
    device = "cpu"
    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50").to(device)

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)

    outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.9)[0]

    detected_objects = ""
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        detected_objects += "[{}, {}, {}, {}]".format(int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        detected_objects += " {}".format(model.config.id2label[int(label)])
        detected_objects += " {}\n".format(float(score))
    
    return detected_objects

    