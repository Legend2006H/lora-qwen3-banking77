# Visual assets

The playground, light theme, mobile layout and evaluation screenshots were captured in Chromium against the running FastAPI app. Timings are specific to that run. The [training chart](loss.png) uses [the actual trainer log](../lora-banking77/outputs/loss.csv). Training loss was logged every 25 steps. Validation loss was measured at the end of each epoch.

The [card illustration](../lora-banking77/web/cards.webp) was generated with the built-in image generation tool and encoded as WebP. The prompt is recorded below.

```text
Use case: product-mockup
Asset type: transparent cutout hero artwork for a premium banking interface
Primary request: A sculptural, precise high-end 3D studio product render of three super thin anonymous bank cards suspended in mid-air, in a dynamic loose staggered fan, no surroundings. Exquisitely art-directed tactile material studies, luxury design studio, editorial financial technology brand.
Composition: landscape wide 3:2 image. The three cards overlap, spread out horizontally and each tilted at a different angle like an exploded stack, left one brushed charcoal almost black metal, middle one translucent luminous pale lavender ribbed acrylic, hero foreground card on the right a gorgeous rich saturated blue-violet anodised titanium bank card, rounded corners, silver EMV chip on left, delicate contactless symbol, intricate engraved flowing fine-line guilloché wave pattern visible in the violet metal. Strong diagonal perspective from upper left, seeing the full broad face of the purple card and glints of the thin edges. Each card has bank-card proportions. Cleanly separated layers with realistic depth and contact shadows cast onto the cards only. Fit the whole group in frame. Fill the width.
Lighting: large softboxes, glints of iridescent silver on the bevels, nuanced matte micro grain and soft reflections. Contemporary, boldly graphic, photorealistic.
Constraints: isolated group floating on fully transparent background, NO typography or numbers anywhere, NO letters, NO logos, NO spheres or coins or other objects, no floor, no border, no shadows outside group.
```
