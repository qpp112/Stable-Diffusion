**SDXL 1024x1024, 20 DPM-Solver++(2M) steps, seeds 0-15: "a photograph of a red fox in a snowy birch forest, golden hour, 85mm"**

| Config | images | PSNR vs fp16, mean (dB) | min | max |
|---|---:|---:|---:|---:|
| fp16 | 16 | - | - | - |
| compile | 16 | 43.2 | 31.8 | 49.7 |
| int8 | 16 | 29.8 | 21.8 | 36.4 |
