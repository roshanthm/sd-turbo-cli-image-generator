import torch
from diffusers import AutoPipelineForText2Image

# Load SD-Turbo model
pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float16,
    variant="fp16"
)

# Move to GPU
pipe.to("cuda")

# Ask user for prompt
prompt = input("Enter your text prompt: ")

print("\n⏳ Generating image...\n")

# Generate image
image = pipe(
    prompt=prompt,
    num_inference_steps=1,
    guidance_scale=0.0
).images[0]

# Save output
image.save("output.png")

print("✅ Image saved as output.png")
