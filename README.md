# ChatDiffusion

ChatDiffusion is ChatGPT-style image creation running locally on an open-weight model. You talk to an assistant that reasons about what you want, then makes and edits the pictures. You can chat, brainstorm and discuss pictures in the same conversation. The name is a play on ChatGPT and Stable Diffusion.

Powered by Ideogram 4.6 Dev. Its Qwen3-VL text encoder reads images and writes replies, and its diffusion model renders them. The standard installation shares one encoder across both tasks.

## Install and start

Open the project in Pinokio, click **Install**, then **Start** and **Open Web UI**. Use **Update** on an existing installation. Pinokio assigns the web address at launch.

Installation checks the structure and length of the managed Safetensors files and verifies both SwinIR checkpoints by SHA-256. If a download was interrupted, run **Install** again. It keeps an invalid file beside the original path with an `.invalid-…` suffix before fetching a replacement. Structural checks cannot detect all changes to tensor data. The app runs locally after installation.

ChatDiffusion starts in dark mode. The theme button in the upper right switches between light and dark. Your browser remembers the choice for that web address.

On NVIDIA, the installer downloads about 13.65 GB of weights for the quantized diffusion model and Qwen3-VL encoder, the Magic Prompt adapter and the VAE. Weights go in `edit-runtime/ComfyUI/models`. ComfyUI's dynamic VRAM manager handles GPU memory with ComfyUI's default settings, and the worker sets no memory limits of its own. The manager loads weights onto the GPU as they are needed and moves them back to system memory when the card runs short. Text generation and editing have been tested on a 20 GB RTX A4500. There a 2016 × 1152 image from text took 91 seconds for the first job and 72 seconds for the next, and added about 7.2 GiB of GPU memory. Smaller cards were simulated on that card with another process holding the rest of its memory. With 7.2 GiB free, as on an 8 GB card, the same image took 96 seconds. With 5.2 GiB free, as on a 6 GB card, it took 7 minutes 47 seconds, and Magic Prompt wrote about 1.2 tokens per second. Performance on a physical 8 GB or 6 GB card is unverified.

Other devices use the BF16 weights and require considerably more memory. For that installation, accept the model terms on Hugging Face and sign in with `hf auth login` before installing. The BF16 path has not been hardware-tested here. [Official BF16 weights](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)

## Choose response effort

The selector beside the composer starts on **Auto**. It applies to new requests in this tab. The separate **Response type** menu still controls whether to chat, generate or edit.

| Effort | Text replies | Image generation and edits |
| --- | --- | --- |
| Fast | Asks the installed Qwen3-VL Instruct model for concise replies | 6 Euler steps for previews. LoRAs, selections and expansions keep 12 steps. |
| Auto | Uses the installed Instruct model | 12 Euler steps |
| Thinking | Uses the optional Qwen3-VL 8B Thinking model for discussion, critique and planning | The same 12 steps as Auto |

All three use Instruct to decide what to do with a message and which pictures it involves. Thinking gives the model more time to plan in words. A direct render uses the existing image pipeline. Fast previews may lose fine detail or change lettering. Natural upscaling runs independently of effort. Creative uses the selected step count with a fixed instruction.

Choosing **Thinking** checks local files first. **Download** fetches about 5.76 GB from [mlx-community/Qwen3-VL-8B-Thinking-4bit](https://huggingface.co/mlx-community/Qwen3-VL-8B-Thinking-4bit/tree/e68aa09bc7df2d41ba8f96e4f12118097b61d19a). Closing the dialog before confirming leaves the previous effort selected. You can close it during a download and keep working. Open **Image settings → Manage Thinking** to check progress, pause, resume or remove the files. After closing the dialog, select Thinking again when the download finishes. Removal waits until no requests or downloads are using the files.

The two files are verified by SHA-256 and kept in `edit-runtime/ComfyUI/models/chatdiffusion/thinking`. Inference runs locally. The download size understates memory use. Comfy expands the 4-bit weights in memory and uses INT8 for language projections on supported NVIDIA GPUs. Other devices use the expanded weights, which can require over 17 GB of memory in addition to the installed encoder. Thinking can be slow, especially with CPU offload. Only the final answer is shown or saved. If the model reaches its limit without finishing, try a shorter request or Auto.

### Apple Silicon

On an Apple Silicon Mac with macOS 14 or newer, ChatDiffusion runs chat, Magic Prompt, Thinking and rendering in one [MLX](https://github.com/ml-explore/mlx) process. It does not use PyTorch for these tasks. [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) runs Qwen3-VL from the 8-bit [mlx-community/Qwen3-VL-8B-Instruct-8bit](https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-8bit/tree/a0093b9b5fda6f76ddd4a462c6830ae7c4fe47ec) checkpoint. The same weights encode the image prompt, and they write Magic Prompt instructions with Ideogram's Magic Prompt adapter. [mflux 0.25.0 with fused attention for Ideogram 4.6](https://github.com/cocktailpeanut/mflux/tree/26d2f1ddfeedc4c8791ecd0de5fe544b72fca1d9) runs the Ideogram 4.6 image model and the VAE from the BF16 files. Every platform runs the same job flow, `backend/pipeline.py`: which pictures an edit reads, how Magic Prompt prepares the prompt, what the image model starts from, when Snapback runs and how the result is finished. The Mac supplies MLX's inference for those steps, as Windows and Linux supply ComfyUI's, so chat, edits, selections, expansions, references and LoRAs behave the same everywhere. `backend/test_pipeline.py` checks that both runtimes go through that flow. `backend/test_mac_parity.py` checks the Mac's token sampling, picture preprocessing, Magic Prompt, scheduler, noise, masked sampling and Snapback against ComfyUI's own code. Results still differ slightly from an NVIDIA PC: the Mac reads the BF16 image model and an 8-bit Qwen where NVIDIA reads 4-bit weights, and MLX draws different random numbers than PyTorch, so the same seed writes a different Magic Prompt instruction. Natural upscaling uses SwinIR in ComfyUI.

**Install** sets this up in `edit-runtime/mlx-env` and `edit-runtime/mlx-models`. It skips the 17.5 GB BF16 Qwen3-VL encoder, which only the ComfyUI pipeline reads. Model downloads total about 29.6 GB: 18.6 GB for the image model, 9.9 GB for the 8-bit Qwen3-VL, and 1.2 GB for the VAE, Magic Prompt adapter and SwinIR checkpoints. The installer verifies the Qwen3-VL files by SHA-256 and samples a tiny test model on Metal with zero, one and two references. If **Start** reports that image generation is unavailable, run **Install** again. Intel Macs and macOS 13 are not supported, because the pinned PyTorch has no build for them. **Install** stops there before downloading anything.

Making pictures needs a Mac with at least 24 GB of memory. With 24 GB, new pictures can be up to about 864 × 864. Full-size pictures need 32 GB. **Install** warns about this on smaller Macs before the download.

On a 64 GB M1 Max running macOS 27.2, MLX matched ComfyUI on the same seed and settings at 12 steps. The table compares the two outputs as PSNR, where higher means closer. Above 50 dB the pictures are visually identical. Around 36 dB they differ in fine detail, because the long text-to-image and selection runs accumulate small numerical differences.

| Job | PSNR |
| --- | ---: |
| Text to image | 36.9 dB |
| Reference edit | 57.4 dB |
| Selection edit | 36.3 dB |
| Expansion | 53.0 dB |
| Composition from references | 56.7 dB |
| Creative upscale | 55.9 dB |
| LoRA | 35.6 dB |

Another app was using the GPU during the timing runs, so the times are rough. Sampling a 512 × 512 image took 44 seconds with MLX and 140 seconds with ComfyUI. Magic Prompt writing took 14 to 63 seconds with MLX and 52 to 249 seconds with ComfyUI. The MLX worker plans for at most half of the Mac's memory, so macOS and other apps keep the rest. When a picture would not fit there with MLX's default attention, the image model uses MLX's fused attention kernel instead. Its memory grows with the picture's size rather than with the square of it, so large edits fit, but each step takes longer. Before loading a model, the worker also checks macOS's memory pressure. If it stays high after ChatDiffusion unloads the models the step does not need, other apps are using the memory, and the job stops with `memory_pressure` instead of making macOS move them to disk. On a 64 GB Mac the Qwen3-VL model and the image model take turns. A 1080 × 765 edit with Magic Prompt peaked at a 23 GB worker footprint. The 8-bit image model loads instead of the BF16 one when the BF16 model, the VAE and 7 GB of headroom exceed that half.

## Start a conversation

Choose **New chat** and type in the message box. ChatDiffusion automatically decides whether to reply, generate an image or edit one for each message. Attach pictures to discuss them or start with text alone. Press Enter to send or Shift + Enter for a new line. Try sending these as separate messages in one chat.

1. “Give me three ideas for a scary found-footage photo in Tokyo.”
2. “Write a detailed image prompt for the second one.”
3. “Generate it.”
4. “What would you improve about this image?”
5. “Yeah, do that.”

Replies appear as Qwen writes them. **Copy** copies the reply. The local model has no live web search.

After a numbered brainstorm, ask for a prompt or a picture using the idea you want. The model works out which idea you mean from the conversation. A request for a written prompt stays in the chat. You can branch from the brainstorm to try another idea.

Agreeing with a reply is typed, for example "do it". It goes through the same reading as any other message. Under each result a line says what ChatDiffusion did with your message; **Not this** stops it and sends the same message again as words, a new picture, or a change to a picture you pick.

If ChatDiffusion asks which picture to change, pick one of the pictures shown under the question. Your message is sent again as a change to that picture. You can also describe the picture in a new message.

In **Auto**, local Qwen reads your message together with the conversation and decides between a reply in words, a new picture and a change to a picture. A picture request that says by itself what to make or change goes to the image model exactly as you typed it. One that points at the conversation, such as “do it” or “the second one”, is written out from the conversation first. Qwen decides which it is. In the measurements it got that wrong for about one message in twelve. ChatDiffusion checks that the pictures it names exist on this branch before rendering. Qwen can misread a request. In the measurements that was about one message in twenty, and about one in five when several pictures were involved. [SPEC.md](SPEC.md) lists the misreads that were measured. Use **Text only** when you want to be sure the conversation stays in words.

A completed edit appears as a new image in the chat.

For an occasional override, open the sliders button and choose **Image settings → Response type**. **Text only** requests a written reply, **New image** starts a fresh composition, and **Edit** changes an image. The choice applies to one message. Once it’s queued, the next message uses **Auto** again.

**Follow-up questions.** Asking “How would you do it?” after an image critique asks for a short recommendation. “Why does the lighting look fake?” asks Qwen to inspect the picture again. “Turn those suggestions into a prompt” asks for the prompt itself. You can request a different length or format. These replies keep the active image available for your next edit. Attach a picture or specify its number to make sure Qwen sees it.

**References.** Attach PNG, JPEG or WebP files and explain what to take from each. For example, “Take the woman from the first image, put her in the location from the third image, and use the drawing style from the last one.” You can also describe the pictures directly, as in “Put the dog on the spotted sofa and keep the plain brown wall.”

- With new attachments, use the numbers on the thumbnails. If numbering starts at 2, the current image is 1.
- Drop files into Chat or use the plus button. If a file fails to upload, retry its thumbnail to keep the numbering, or remove it and check the numbers before sending.
- In chat without new attachments, count each upload and completed image once from the start of the current branch. Referring to an existing picture or discussing it in the editor adds no slot. Say “second upload” or “last generated image” to count just that kind. A missing image keeps its place and appears as unavailable.
- In a chat with one scene and its edits or upscales, ordinary changes apply to the current picture. You can also borrow a detail from an earlier version. For precise control, name both images, as in “Copy the colors of image 1 to image 3.”
- When you discuss an older picture, say which picture you mean when you ask for the change, or open it with **Edit**.
- Put exact lettering in quotes so it is copied as written. Quoted speech can be printed as text too. Check the final image for spelling.
- To choose the picture yourself, click it and use its editor. A picture request typed there always changes that picture, and only pictures you attach to that message come along. To take something from another picture in the conversation, attach it, or ask in the chat without opening a picture. **Branch** under a picture does the same for the first message of the new chat.
- Click the dimensions or **Details** below a result to inspect the render settings, source images and resolved prompt. The renderer numbers its own inputs starting at 1 with the edit canvas first. If you choose the second of two alternatives, it becomes the only input and is called “image 1” in the resolved prompt. A transfer keeps both the target and its source.

When you edit a picture, ChatDiffusion uses the conversation to resolve the request. The renderer receives the chosen pictures and the resolved instruction. It no longer adds past image prompts to every edit.

If an edit returns exactly the same pixels at the same size, ChatDiffusion marks it **Image unchanged**. The result and seed stay available for inspection. The API reports `unchanged: true` for that result. A pixel difference alone cannot tell you whether an edit achieved your goal.

The model picks among the pictures of the branch from a numbered list of one-sentence descriptions. Qwen writes each description locally the first time a picture is needed. The list holds at most the 50 most recent pictures. ChatDiffusion saves descriptions in `backend/outputs/.visual-memory` for reuse. You can remove that cache while the app is stopped. The original pictures and conversation records stay intact.

For a transfer, describe the picture to keep and the detail to take from another picture. For example, “Put the sailboat in the harbor from the sunset photo.” When you describe the pictures by their contents, ChatDiffusion checks which scene to keep separately from finding the matching photos. It checks the choices in both orders and asks for clarification if they disagree. Similar pictures can still be confused. Use explicit image numbers for precise control.

Edits use the same Ideogram editing pipeline whether you change the lighting, replace a subject or request a different artistic style. The model may apply a style unevenly. To restrict a change to one area, use **Rectangle** or **Brush**.

**History.** Your chats, including text-only chats, are saved in `backend/outputs`. Search the sidebar or browse by date to reopen a conversation after restarting. Each branch has its own context. The model receives a bounded recent history of up to 12 exchanges, with shorter context for the initial action decision. It can reuse the current image and recent uploads on that branch. Reattach older files if necessary. The gallery and version counts include only rendered pictures.

**Branch from here** opens a separate chat at a completed message. For example, after exploring the first idea in a list, branch from the list and try the second idea. Later messages stay in the original chat.

- Under a text reply, choose **Branch from here** next to **Copy**. Under an image, choose **Branch**.
- In **Edit** or **Expand** on a saved image, turn on **Branch** beside the submit button to send that change in a new sidebar chat. It inherits the conversation through the selected image. The edit keeps your prompt, selection and references. Opening Expand from Edit carries over the prompt, rectangle and Branch setting. The option applies to one submission. Canceling leaves the sidebar unchanged.
- To revise your own prompt, hover over it and click the branch icon. On touchscreens the icon appears beside the message. The new chat opens with the prompt and its attachments ready to edit. Send when ready.
- Use **Branched from** to return to the source message, or reopen either chat in the sidebar. Branching saves a link in local history without running the model or copying image files. Keep the source files with your history.

**Performance.** Text and image requests share one local queue. The first request loads the runtime. A chat worker stays available for five minutes of inactivity and can hand the encoder to a render. After rendering, the worker unloads the models and keeps the runtime available for 90 seconds. It can reuse the last deterministic Low description for an identical prompt and resolution. Edits and sampled descriptions always run their own preparation.

**Recovery.** Unsent instructions, references and selections stay in this tab until you reload or close it. For failed jobs, **Details** shows the error and **Edit request** copies the prompt into Chat. **Retry** is available when the tab still has the original request and its parent is usable. The tab keeps up to 40 requests for retry, excluding variation batches. After a memory error, a smaller retry may be available with its exact dimensions.

You can queue another text message while a turn is running. If you attach more images, the composer waits for the previous turn to finish so it can assign the correct image numbers. At startup the backend removes unsent browser uploads older than seven days. Submitted files, ordinary API uploads and files from older releases are kept.

**Diagnostics.** Find the job ID in `/api/jobs` and look for it in the Pinokio start log. Each completed or failed job writes a JSON summary with the decision, action, stage timings in milliseconds and any error code. The summary omits message text and filenames. Other runtime output can include local paths or exception details, so check it before sharing. If the worker stops reporting progress for 15 minutes, the backend stops it and starts a new worker for the next request. Set `CHATDIFFUSION_WORKER_TIMEOUT` in seconds to adjust the inactivity limit for slower hardware.

## Creative freedom

Open **Image settings** with the sliders button and choose **Creative freedom**. A new chat starts on **Low**. In **Auto** and **New image**, you can choose a level even if the chat already contains images. It applies only when generating a new image from text. The setting is hidden in **Text only** and **Edit**, with attached references, or with an active layout.

| Level | How ChatDiffusion prepares your prompt |
| --- | --- |
| **Low** | Ideogram's Magic Prompt writes the scene description in one pass. It stays close to your prompt. |
| **High** | Magic Prompt first writes a creative brief and then the scene description. It can change the composition or invent details. This is the original workflow. |

Both levels send their description to the same 12-step renderer. Ordinary chat, reference images, edits, layouts and structured captions use their existing workflows.

To try another level on a text-generated image, open **More** below the result, choose **Regenerate**, select a level and confirm. ChatDiffusion reuses the saved request, resolved prompt, seed, dimensions and LoRA. Use the version arrows in the same chat to compare results or continue from either one. Earlier eligible Ideogram 4.6 images appear as **High**. Images saved as **Medium** were made the way **Low** works now. Images saved as **Low** before 16 December 2026 used a writer that has been removed. Regenerate one at **Low** to redo it with the current writer.

## Browse your images

In Chat, the latest image and the version you select can show a small preview while the full PNG loads. If loading fails, **Try again** reloads the saved file without running the model.

Switch between **Chat** and **Gallery** without losing your chat draft, attachments or scroll position. **By chat** shows the newest matching image from each conversation. **All images** shows every matching result. Searching for a prompt also finds edits made from that image.

Open a thumbnail to inspect or edit the image. The arrows beside the counter move through the visible chats or images. The thumbnail strip shows other matching versions in the same chat. On a phone, tap **Versions** or **Matches** to reveal the strip. **Open in chat** jumps to the selected image in its conversation. When you queue work from Gallery, you can keep browsing or choose **View in chat** to follow progress.

To use a saved image in a new draft, open **Image settings → Response type → Edit** in a chat without an image. Select **Gallery** above the prompt, open a version and choose **Use image**. Your instruction stays in place.

- In the search field, press Down to enter the grid. Navigate with the arrow keys or press Home or End to jump to the first or last result.
- In the editor, Left and Right browse results. With the thumbnail strip focused, they move between versions. In a text field or on a selection, the arrows work within that control.
- Click or tap the empty space around the image to close the viewer, or use **×**. Esc also closes the viewer. If you switched from **Fit** to **Full size**, the first Esc returns to **Fit**.
- In Gallery, Esc clears an active search, then returns to Chat on the next press.

## Generate and edit

- **New image.** Pick a resolution and aspect ratio directly in the composer. The ratio menu previews each shape and its pixel dimensions. Switching from square to 16:9 at the smallest size changes 512 × 512 to 672 × 384. The size tier stays the same, and this browser remembers both choices. [Ideogram 4.6 model](https://github.com/ideogram-oss/ideogram4.6)
- **Edit an upload.** Choose **Edit a photo** and pick a single PNG, JPEG or WebP to open the editor immediately. If you attach or drop an image in Chat, click **Edit** on its thumbnail to select an area before sending your first message. You can also type a whole-image instruction directly in Chat. [Ideogram image editing workflow](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy#workflows)
- **Continue a conversation.** Open it from the sidebar and reply to continue the branch on screen.
- **Ask about or edit an earlier image.** Open the image to see its saved prompt. The editor uses Auto with the opened image selected as image 1. A question gets a text reply in the chat. A direct change request edits that image. Attach additional references in order and refer to their numbers, for example “Put the girl from image 2 on the crosswalk and replace the car with the bus from image 3.” In a new conversation, the first attachment becomes image 1. Use the version arrows to switch between continuations. Edits to a shared image appear in the branch where you made them. While this page stays open, you can close the editor or browse other images and return to each image’s unfinished draft and selection.
- **Restyling a photo.** Name the look in drawing terms. On one test photo, “Make it a Studio Ghibli anime illustration” redrew the person in 6 of 6 edits and left the background a photograph. “…in Studio Ghibli’s signature soft watercolor style” redrew her in 2 of 8, and most of the rest came back almost unchanged. A pencil sketch covered the whole picture in 2 of 2. “make this junji ito manga style” redrew the person in 6 of 6, in black and white in 2 of 6, and changed the background in 1 of 6. A larger **Edit resolution** gives finer lines but did not make the style reach the background. An edit keeps the look of its source, so the whole picture in a new style is not reliable. Asking for a new picture in that style gets the style, but it is a different picture.
- **Edit part of an image.** Choose **Rectangle** and drag a box, or choose **Brush** and paint the area. Drag inside a rectangle to move it or use its handles to resize it. The brush slider shows the diameter in screen pixels. Each tool remembers its own selection. **Whole image** applies the next edit to the entire picture. Describe the change and press **Send**. The selection constrains that edit. Questions show the model the full picture.

  To start a rectangle from the keyboard, focus **Rectangle** and press Enter. Use the arrow keys to move the focused box and Shift + arrows to resize it. **Undo** reverses the last adjustment, stroke or **Clear**. With the selection tools or box focused, Ctrl + Z (Command + Z on Mac) also undoes the last change.

  Paint the full area you want to change, including room for details like shadows or a glow. The renderer uses the selection during generation, then blends the result through the original selection so every pixel outside it stays unchanged. Ideogram 4.6 sees a close-up as image 1, followed by any references you attach. Describe any needed context outside that view. For lettering, include the exact characters you want to see. The output retains the source dimensions. The model can redraw details inside the selection, including a person's likeness.

- **Place objects or lettering.** Open **Image settings**, choose a canvas size and select **Layout**. If there’s already an image in the chat, set **Response type** to **New image** first. Draw a region or choose **Add region**. Select **Object** and describe it, or select **Text** and enter the exact lettering. You can set a color for each region and describe the background. A layout needs at least one region.

  Drag a region to move it, drag a handle to resize it, or choose **Redraw** to replace its bounds. Esc cancels a redraw. With the canvas focused, the arrow keys move the selected region and Shift + arrows resize it. Choose **Apply layout** and send your prompt. The app sends it as an Ideogram structured caption. If a layout is paused, choose **New image** and remove any attached references to use it again.
- **Apply a diffusion LoRA.** Place an Ideogram 4.6 linear LoRA file in `app/models/loras/` and select it under **Image settings → Advanced**. This directory survives a runtime reset. The list refreshes automatically and also includes diffusion adapters in the runtime’s ComfyUI LoRA folder. Include the adapter’s trigger words if it calls for them. The loader supports Diffusers A/B and Comfy up/down linear weights and checks every targeted layer. [Example yarn-art adapter](https://huggingface.co/linoyts/ideogram-4.6-yarn-art-lora)
- **Queue another turn.** Switch conversations or start a new chat while an image renders. Send adds the request to the server queue. The GPU renders one job at a time in submission order. A follow-up to a pending turn uses that turn’s finished image. In the sidebar, a spinner marks the running chat and a clock marks chats waiting in the queue. Open a chat to see detailed progress, even after a page refresh.
- **Track a render.** Each bar segment represents one stage, from starting the renderer to saving the image. Prompt writing shows the number of tokens produced so far. Sampling shows how many of the 12 steps have finished. Elapsed time starts when the job leaves the queue.
- **View an image at full size.** Choose **More** then **Full size** below a Chat result, or choose **Full size** at the top of an open image. At 100%, drag, scroll or use the arrow keys to inspect larger images. Choose **Fit** to return to the editor with your draft and selection intact.
- **Save an image.** Click the image and choose **Download** at the top of the viewer. Pick the original PNG or a 2× or 4× copy. If the copy needs upscaling, keep the tab open until the download starts. You can also return later to download a completed copy. The app stores PNGs, uploads and conversation metadata in `backend/outputs`. **Reset** removes the model runtime and keeps this directory.

**Image settings** shows the controls available for the current task. Whole-image edits default to **Auto**, which keeps the picture's own size up to 1536² pixels, the largest canvas the composer offers. A 480 × 640 image stays 480 × 640. A larger picture, such as a 4× upscale or a phone photo, is edited at that area in its own shape: a 5376 × 3072 picture is edited at 2032 × 1161, and the settings button shows that size before you send. Upscale the result again when you are done. **Original size** edits at the picture's full size, which takes far longer and far more memory on a large picture. **Standard** targets about 0.8 MP, **Fit source** also avoids enlarging smaller inputs, and **Small** targets about 0.25 MP. At every size the picture fills its canvas. For off-grid sizes, the model works on the nearest smaller 32-pixel grid and restores the canvas dimensions during finishing. Larger canvases and additional references cost more memory. The model accepts up to 4096² output pixels in total, sides from 256 to 8192 pixels, and aspect ratios through 6:1. Its references share a 20,480-token budget. [Inference limits](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md)

With another process holding all but 7.2 GiB of the RTX A4500, a 1920 × 1080 edit with three input images took 2 minutes 44 seconds and a 2394 × 3000 single-image edit took 8 minutes 41 seconds. With the card's full memory the three-image edit took 1 minute 58 seconds, and a 5376 × 3072 picture edited at the default size, 2032 × 1161, took 1 minute 56 seconds.

## Image tools

Choose **Upscale** under a result or in the image viewer to see the available sizes. Select **2×** or **4×** under **Natural** or **Creative** to start processing. Closing the menu leaves the queue unchanged. The viewer’s **Download** menu also lets you upscale and save a copy.

Each new upscale adds a message to the same chat with a thumbnail of the source. The original stays in place. The sidebar shows the active method, scale and progress. Choose **View** in the Upscale menu to jump to an existing copy, including older Real-ESRGAN files.

Follow-up edits use the latest image. Editing an enlarged image can require more memory. To work at the earlier resolution, choose **Edit** on the original. Choose **Expand** under an image to extend its canvas. Open **⋯ More** for **Variations** and **Regenerate** when available. You can also open an image in **Gallery** to use the editor tools.

- **Natural** uses [SwinIR-S](https://github.com/JingyunLiang/SwinIR) to enlarge overlapping tiles at the requested scale while preserving existing detail. Install and Update include both native models (34.4 MB combined). Existing Real-ESRGAN weights are left in place. The output limit is 8192² pixels in total and 16,384 pixels per side.
- **Creative** uses the installed Ideogram 4.6 model to reconstruct details from the original image. This takes longer and can alter textures, faces, text or objects. It uses 6 steps on Fast and 12 on Auto or Thinking. Choose a size within the Ideogram limits of 256–8192 pixels per edge, 4096² total pixels and a maximum 6:1 aspect ratio.
- **Compare** opens a slider between the original and the displayed copy. At **100%**, drag the picture or focus it and use the arrow keys to pan. Hold Shift for larger steps.
- **Variations** reuses the saved image instructions, references, dimensions and LoRA. Under **More image actions → Variations**, choose 2 or 4 random versions or **Use a seed** for a single version. Choose a thumbnail in the version picker to continue from it. This works on saved full-image renders with a reusable caption, including layouts and edits. Uploads, selection edits, expanded canvases and upscales have no replayable full-image description. **Regenerate** changes the prompt preparation level and holds the seed fixed.

### Repeating a result

Open **Image details → Copy seed**. To repeat the whole request, start from the same point in the conversation and enter the same message and references. In **Image settings → Advanced → Seed**, paste the number before sending. The seed clears after the request. Leave it blank for a random seed. This field also works in the image editor.

When you send a prompt, the seed can affect both the written image instructions and the final render. **Variations → Use a seed** skips the writing step and uses the selected image's saved instructions. Variations of older results marked **Redrew whole image** now use the standard edit pipeline, so the same seed can produce a different result. For close reproduction, match the effort, renderer, image size, models and other settings. Results can vary between devices or model versions.
- **Expand** lets you drag edges and corners, enter each margin in pixels, or choose a canvas preset. Describe what to add or leave the prompt empty. The model fills the new space and ChatDiffusion copies the original pixels back into place. Check the join, especially around objects cut off at an edge. The usual Ideogram canvas limits apply to the expanded image.
- **Expand a selection.** Open an image, choose **Rectangle**, draw around what you want to keep and click **Keep selection & expand**. For example, place the rectangle just inside a screenshot’s black borders. The preview and model use only that rectangle. Margins start from its edges. The selected pixels stay identical in the new image, and the original file stays intact. Cancel to adjust the rectangle, or choose **Whole image** to expand the entire source. Sending an ordinary rectangle edit still changes the inside of the selection.

## HTTP API

Use the origin shown in **Open Web UI**. The examples use `http://127.0.0.1:8123` as a placeholder. Chat, generation and edit requests return newline-delimited JSON. Read through the final `done` or `error` event. Image results include `image_id`, `image_url`, `width` and `height`. Diffusion renders also include `seed`.

Set `effort` to `fast`, `auto` (default) or `thinking` on a chat or render request. The installation sets the renderer: `mlx` on Apple Silicon with macOS 14 or newer, where `/api/health` reports `backend_features.mlx`, and `comfy` elsewhere. An optional `renderer` field must match it. Check the completed job's `engine`, `steps` and `renderer` for what ran. A chat request that needs a missing Thinking model returns HTTP 409. Submitting a job never starts a download.

| Method | Path | Request or response |
| --- | --- | --- |
| GET | `/api/models/thinking` | Returns `state` (missing, paused, downloading, ready or error), `received` and `total` bytes, `in_use` and any `error`. Verification is included in downloading. |
| POST | `/api/models/thinking` | After user confirmation send a JSON object with `action` set to `download`, `pause` or `remove`. Download resumes a partial transfer. Poll GET until ready. |
| POST | `/api/chat` | Send `message`, optional `parent` turn ID, `mode` (`auto`, `chat`, `generate` or `edit`) and uploaded `reference_image_ids`. Optional `width`, `height`, `edit_size`, `seed` and `lora` configure renders. In `auto`, `chat` or `edit`, `image_id` pins a specific source. An optional `selection` on that source applies if the turn edits it. |
| POST | `/api/branch` | Send a completed turn ID as `source`. The default `side` of `assistant` includes the reply. Use `user` to start before that prompt and supply your revised message on the next request. Optional `origin` identifies the source chat for the return link. HTTP 201 returns a JSON `item` with `action: "branch"`. Use `item.id` as the next request’s `parent`. |
| POST | `/api/generate` | Send `message` and optional `width`, `height`, `seed`, `layout` and `lora`. The default canvas is 1024 × 1024. |
| POST | `/api/regenerate` | Send a saved text-to-image `image_id` and `creative_freedom`. The server restores the original settings and creates a new image ID. |
| POST | `/api/upscale` | Send `image_id`, `factor` (2 or 4) and optional `upscale_mode` (`natural` by default or `creative`). Use `parent` to append after a later chat turn while enlarging the chosen `image_id`. A saved image defaults to its own ID as parent. Creative accepts `effort` and `renderer`. Results include `action` set to `upscale`, `factor`, `upscale_mode` and `engine` (`swinir` or `ideogram4.6`). `/api/health` lists available factors in `backend_features.upscale` and `backend_features.creative_upscale`. |
| POST | `/api/expand` | Send `image_id`, `margins` with integer `left`, `top`, `right`, `bottom` pixel counts, and optional `message`. At least one margin must be positive. Optional `selection` specifies `x`, `y`, `width` and `height` in whole source pixels from the top left. Margins are added to the selection size. Brush masks are unsupported. Jobs and history report `edit_method` as `expand` and, for a rectangle, `selection_bounds` as `[left, top, right, bottom]` with exclusive right and bottom edges. |
| POST | `/api/variations` | Send a saved `image_id` where history reports `can_vary`. For a single version, supply `seed` (integer from 0 through 9007199254740991) and optionally `count: 1`. For a random batch, use `count: 2` or `count: 4` without a seed. On success, HTTP 202 returns `item` for the first job and `items` for a batch. Poll `/api/jobs` for progress. Each job records `meta.variation_of`. |
| POST | `/api/upload` | Send raw image bytes, up to 25 MB. Returns `image_id`, `width` and `height` after applying the photo’s orientation. |
| POST | `/api/edit` | Send `message` and the base `image_id`. Set `parent` to its generated image ID to continue a thread. Omit `parent` for a new thread from an upload. Send additional IDs in order as `reference_image_ids`. The single-reference field `reference_image_id` also works. Optional settings include `seed`, `edit_size` and `lora`. |
| GET | `/api/history` | Returns turns in `items` with thread links in `meta.parent`. Text turns contain `reply`. Filter by `image_url` for the gallery. `meta.attachments` records the chat uploads. The numbers in `meta.render_prompt` refer to `init_image` followed by `reference_images` in render order. |
| GET | `/api/image?path=/image/IMAGE_ID.png` | Returns the original PNG. Append `&thumbnail=1` to the result's `image_url` for a JPEG preview up to 560 pixels on its longest side. |
| GET | `/api/health` | Check `backend`, `backend_engine`, and the `chat`, `text_to_image` and `native_edit` flags in `backend_features`. |
| GET | `/api/jobs?after=0` | Returns job updates, a queue instance ID and a cursor. Use the returned cursor as `after` on the next poll. Start again at zero when the instance changes. When `history_required` is true, merge `/api/history` before applying the returned jobs. |

Each `text` event contains the full response so far in `text`. Replace the previous preview. The `done` event includes `id` and `action` (`chat`, `generate`, `edit` or `upscale`). Use that `id` as the next message's `parent`, including after a text reply.

Completed chat turns include `reply` and `decision` in the stream, jobs and history.



Completed turns expose `canvas`, the active image ID or `null`. Wait while `canvas_pending` is true before numbering new attachments. A chat turn’s `decision` records how the request was interpreted. Its `action` records what the app actually did, including a text clarification if it could not identify the requested image.

Failed jobs and streamed errors may include `error_code` (`invalid_request`, `reference_limit`, `memory_budget`, `memory_pressure`, `out_of_memory`, `worker_exit`, `worker_timeout` or `inference_failed`). When `retry` is present, display its `width` and `height` and merge `retry.changes` into the original request if the user opts in. When a failed chat render supplies `retry_of`, send that ID with the same mode and parent to reuse the resolved request while the failed job is still available. Memory availability can change between attempts. Only uploads sent to `/api/upload?draft=1` opt in to expiry.

`/api/chat`, `/api/generate` and `/api/regenerate` accept `creative_freedom` as `low` (default) or `high`. The field appears on eligible completed images and in history. Regenerations keep the same `meta.parent` and record `meta.regenerated_from`. When the original prompt started a chat, `meta.variant_root` links the alternative back to the original root.

To submit without holding a connection open, send the header `Prefer: respond-async` on a chat, generation, regeneration, upscale, expand or edit request. HTTP 202 returns `job_id` and the queued `item`. Poll `/api/jobs` for the current `reply` and status. Use the queued ID as `parent` for a follow-up. Wait for completion before regenerating.

On `/api/chat` with a pinned image, `/api/edit` and `/api/expand`, pass the source chat's root ID as `branch_origin` to start a separate chat through the saved `image_id`. The async response includes the branch link and the queued job in `items`. To retry a failed job in that chat, omit `branch_origin` and set `parent` to the returned `item.meta.parent`.

The live queue retains every queued or running request and the 128 most recent finished entries, including failures and branch links. Older successful turns remain in `/api/history`. When a polling cursor expires, the response includes all retained jobs and sets `history_required` to true. A job missing from both history and the refreshed queue has no recoverable result.

On `/api/edit`, set `edit_size` to `auto` (default), `original`, `standard`, `source` or `small`. `auto` keeps the picture's size up to 1536² pixels and fits a larger picture to that area in its own shape. The job and saved history include the actual dimensions. You can also supply a structured `instruction_caption` as the message. Both render routes accept a `lora` filename from `backend_features.loras` in the health response.

When `backend_features.selection_edit` is enabled, add `"selection":{"x":318,"y":306,"width":78,"height":83}` to an edit request for a finished image. These are integer source pixels measured from the top left. For a painted area use `"selection":{"mask":"data:image/png;base64,…"}` with a transparent PNG matching the source size. Alpha marks the area to replace. The data URL can contain up to 950,000 characters. Region edits accept sources up to 4096² pixels in total and up to 49 additional references. They use the Standard render budget for the crop, override `edit_size` to `original` for the result, and report `edit_method` as `selection`.

On `/api/generate`, a layout contains a background string and an ordered list of regions. For example, `{"background":"Cream paper","elements":[{"type":"text","bbox":[50,100,250,900],"text":"FOX","desc":"Bold headline","color":"#A12B19"}]}`. Coordinates are top, left, bottom and right on a 0–1000 grid. Object regions use `"type":"obj"` and a description.

Each job lists its ordered `stages` and current `phase`. During prompt writing, `progress` reports tokens written with a total of zero because the final length is unknown. During sampling, it reports the current step and total steps.

### JavaScript

```js
const base = "http://127.0.0.1:8123";

async function chat(message, parent) {
  const response = await fetch(base + "/api/chat", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({message, parent})
  });
  const last = JSON.parse((await response.text()).trim().split("\n").at(-1));
  if (last.type !== "done") throw new Error(last.error || last.message);
  return last;
}
const ideas = await chat("Give me three ideas for a book cover.");
console.log(ideas.reply);
const branch = await fetch(base + "/api/branch", {
  method: "POST", headers: {"Content-Type": "application/json"},
  body: JSON.stringify({source: ideas.id})
});
if (!branch.ok) throw new Error((await branch.json()).error);
console.log(await chat("Render the second one.", (await branch.json()).item.id));

// Direct image API
async function render(route, body) {
  const response = await fetch(base + "/api/" + route, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  if (!response.ok) throw new Error(await response.text());
  const events = (await response.text()).trim().split("\n").map(JSON.parse);
  const last = events.at(-1);
  if (last.type !== "done") throw new Error(last.message || "Incomplete response");
  return last;
}

const first = await render("generate", { message: "A red ceramic teapot on a table" });
const variation = await render("regenerate", { image_id: first.image_id, creative_freedom: "high" });
console.log(base + variation.image_url);
const edit = await render("edit", {
  message: "Make the teapot blue",
  image_id: first.image_id,
  parent: first.image_id
});
console.log(base + edit.image_url);
const image_id = first.image_id;
console.log(await render("upscale", { image_id, factor: 2, upscale_mode: "natural" }));
// Omit selection to expand the whole image.
console.log(await render("expand", {
  image_id, selection: { x: 16, y: 0, width: 992, height: 1024 },
  margins: { left: 128, top: 0, right: 128, bottom: 0 }
}));
const batch = await fetch(base + "/api/variations", {
  method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ image_id, count: 2 })
});
console.log((await batch.json()).items.map(item => item.id));
const single = await fetch(base + "/api/variations", {
  method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ image_id, seed: 42 })
});
console.log((await single.json()).item.id);
```

### Python

```python
import json
import requests

base = "http://127.0.0.1:8123"

def render(route, **body):
    with requests.post(f"{base}/api/{route}", json=body, stream=True) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line:
                event = json.loads(line)
                if event["type"] == "error":
                    raise RuntimeError(event["message"])
                if event["type"] == "done":
                    return event
    raise RuntimeError("Incomplete response")

ideas = render("chat", message="Give me three ideas for a book cover.")
print(ideas["reply"])
branch = requests.post(base + "/api/branch", json={"source": ideas["id"]})
branch.raise_for_status()
print(render("chat", message="Render the second one.", parent=branch.json()["item"]["id"]))

first = render("generate", message="A red ceramic teapot on a table")
variation = render("regenerate", image_id=first["image_id"], creative_freedom="high")
print(base + variation["image_url"])
edit = render("edit", message="Make the teapot blue",
              image_id=first["image_id"], parent=first["image_id"])
print(base + edit["image_url"])
image_id = first["image_id"]
print(render("upscale", image_id=image_id, factor=2, upscale_mode="creative"))
print(render("expand", image_id=image_id, selection=dict(x=16, y=0, width=992, height=1024),
             margins=dict(left=128, top=0, right=128, bottom=0)))
batch = requests.post(base + "/api/variations", json=dict(image_id=image_id, count=2))
batch.raise_for_status()
print([item["id"] for item in batch.json()["items"]])
single = requests.post(base + "/api/variations", json=dict(image_id=image_id, seed=42))
single.raise_for_status()
print(single.json()["item"]["id"])
```

### curl

Ask for ideas, then replace `TURN_ID` with the first response's final `id`. Use the returned `item.id` as `BRANCH_ID`.

```sh
curl -N -H 'Content-Type: application/json' -d '{"message":"Give me three ideas for a book cover."}' http://127.0.0.1:8123/api/chat
curl -H 'Content-Type: application/json' -d '{"source":"TURN_ID"}' http://127.0.0.1:8123/api/branch
curl -N -H 'Content-Type: application/json' -d '{"message":"Render the second one.","parent":"BRANCH_ID"}' http://127.0.0.1:8123/api/chat
```

Generate an image, then replace `IMAGE_ID` with the ID from its `done` event. To edit a local image instead, upload it and use its ID as the base of a new thread.

```sh
curl -N -H 'Content-Type: application/json' -d '{"message":"A red ceramic teapot on a table"}' http://127.0.0.1:8123/api/generate
curl -N -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","creative_freedom":"high"}' http://127.0.0.1:8123/api/regenerate
curl -N -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","parent":"IMAGE_ID","message":"Make the teapot blue"}' http://127.0.0.1:8123/api/edit
curl -N -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","factor":2,"upscale_mode":"natural"}' http://127.0.0.1:8123/api/upscale
curl -N -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","selection":{"x":16,"y":0,"width":992,"height":1024},"margins":{"left":128,"top":0,"right":128,"bottom":0}}' http://127.0.0.1:8123/api/expand
curl -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","count":2}' http://127.0.0.1:8123/api/variations
curl -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","seed":42}' http://127.0.0.1:8123/api/variations
curl http://127.0.0.1:8123/api/jobs
curl --data-binary @reference.png http://127.0.0.1:8123/api/upload
```

## Checking changes locally

From the project root, activate the Python environment in `edit-runtime/env` and run the offline tests. The HTTP tests use temporary loopback ports.

```sh
python -B -m unittest discover -s backend -p "test*.py"
npm --prefix app test
```

The optional checks use the installed weights. Run them separately to leave the GPU available for each one. They use synthetic conversations and a temporary output folder.

```powershell
$env:CHATDIFFUSION_RENDER = "1"
python -B backend/test_library.py LiveConversationTests
Remove-Item Env:CHATDIFFUSION_RENDER
```
