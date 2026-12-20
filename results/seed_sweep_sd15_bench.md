**SD15 512x512, 20 DPM-Solver++(2M) steps, seeds 0-15: "a photograph of a red fox in a snowy birch forest, golden hour, 85mm"**

| Config | images | PSNR vs fp16, mean (dB) | min | max |
|---|---:|---:|---:|---:|
| fp16 | 16 | - | - | - |
| compile | 16 | 44.4 | 32.3 | 54.2 |
| int8 | 16 | 19.0 | 15.9 | 25.4 |
