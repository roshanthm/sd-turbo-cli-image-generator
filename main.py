import torch
from diffusers import AutoPipelineForText2Image


pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float16,
    variant="fp16"
)


pipe.to("cuda")


prompt = input("Enter your text prompt: ")

print("\n⏳ Generating image...\n")


image = pipe(
    prompt=prompt,
    num_inference_steps=1,
    guidance_scale=0.0
).images[0]


image.save("output.png")

print("✅ Image saved as output.png")

