from diffusers import AutoPipelineForImage2Image
from diffusers.utils import load_image
import torch

pipe = AutoPipelineForImage2Image.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float16,
    variant="fp16"
).to("cuda")

img_path = input("Enter path to image: ")
init_image = load_image(img_path).resize((512, 512))

prompt = input("Describe how to transform the image: ")

print("\n⏳ Transforming...\n")

image = pipe(
    prompt,
    image=init_image,
    num_inference_steps=2,
    strength=0.5,
    guidance_scale=0.0
).images[0]

image.save("edited.png")
print("✅ Edited image saved as edited.png")
