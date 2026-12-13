# ChatDiffusion

ChatDiffusion lets you chat, brainstorm, discuss pictures and create or edit images in one local conversation. Qwen3-VL writes the replies and reads images. Ideogram 4.6 Dev renders them. Both use the same installed encoder.

## Install and start

Open the project in Pinokio, click **Install**, then **Start** and **Open Web UI**. Use **Update** on an existing installation. Pinokio assigns the web address at launch.

ChatDiffusion starts in dark mode. The theme button in the upper right switches between light and dark. Your browser remembers the choice for that web address.

On NVIDIA, the installer downloads about 13.65 GB of weights for the quantized diffusion model and Qwen3-VL encoder, the Magic Prompt adapter and the VAE. Weights go in `edit-runtime/ComfyUI/models`. The runtime scales its GPU memory budget with available VRAM and offloads weights to system memory. The 8 GB profile allows up to 5 GiB of PyTorch allocations. Text generation and editing have been tested on a 20 GB RTX A4500. Performance on a physical 8 GB card is unverified.

Other devices use the BF16 weights and require considerably more memory. For that installation, accept the model terms on Hugging Face and sign in with `hf auth login` before installing. The BF16 path has not been hardware-tested here. [Official BF16 weights](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)

## Start a conversation

Choose **New chat** and type in the message box. ChatDiffusion automatically decides whether to reply, generate an image or edit one for each message. Attach pictures to discuss them or start with text alone. Press Enter to send or Shift + Enter for a new line. Try sending these as separate messages in one chat.

1. “Give me three ideas for a scary found-footage photo in Tokyo.”
2. “Write a detailed image prompt for the second one.”
3. “Generate it.”
4. “What would you improve about this image?”
5. “Yeah, do that.”

Replies appear as Qwen writes them. **Copy** copies the reply. When offered, **Generate image** or **Apply changes** uses the proposal above it. The local model has no live web search.

For an occasional override, open the sliders button and choose **Image settings → Response type**. **Text only** requests a written reply, **New image** starts a fresh composition, and **Edit** changes an image. The choice applies to one message. Once it’s queued, the next message uses **Auto** again.

**Follow-up questions.** Asking “How would you do it?” after an image critique asks for a short recommendation. “Why does the lighting look fake?” asks Qwen to inspect the picture again. “Turn those suggestions into a prompt” asks for the prompt itself. You can request a different length or format. These replies keep the active image available for your next edit. Attach a picture or specify its number to make sure Qwen sees it.

**References.** Attach PNG, JPEG or WebP files and explain what to take from each. For example, “Take the woman from the first image, put her in the location from the third image, and use the drawing style from the last one.” You can also describe the pictures directly, as in “Put the dog on the spotted sofa and keep the plain brown wall.”

- With new attachments, use the numbers on the thumbnails. If numbering starts at 2, the current image is 1.
- Drop files into Chat or use the plus button. If a file fails to upload, retry its thumbnail to keep the numbering, or remove it and check the numbers before sending.
- Without new attachments, count images from the start of the current branch, including uploads and generated results. Say “second upload” or “last generated image” to count just that kind. Text replies do not count.
- If the destination is unclear, select a thumbnail or reply with its number. To pin the canvas yourself, click the image and use its editor.
- Click the dimensions or **Details** below a result to inspect the render settings, source images and resolved prompt. The renderer numbers its own inputs starting at 1 with the edit canvas first. These numbers can differ from your original message.

Explicit references can reach beyond the recent text history. Visual matching by description looks at a limited set of recent pictures and can confuse similar scenes. If you get the wrong source, name its number. The renderer may still vary details such as a face or the strength of a style.

For an explicit whole-scene art style transfer with at least three selected inputs, ChatDiffusion can redraw the scene using smaller copies of the content references while keeping more detail from the style example. This can soften facial features and fine textures. The source files stay intact. Pin an image in the editor to keep the standard edit workflow.

**History.** Your chats, including text-only chats, are saved in `backend/outputs`. Search the sidebar or browse by date to reopen a conversation after restarting. Each branch has its own context. The model receives a bounded recent history of up to 12 exchanges, with shorter context for the initial action decision. It can reuse the current image and recent uploads on that branch. Reattach older files if necessary. The gallery and version counts include only rendered pictures.

**Branch from here** opens a separate chat at a completed message. For example, after exploring the first idea in a list, branch from the list and try the second idea. Later messages stay in the original chat.

- Under a text reply, choose **Branch from here** next to **Copy**. Under an image, open **More image actions** and choose **Branch from here**.
- To revise your own prompt, hover over it and click the branch icon. On touchscreens the icon appears beside the message. The new chat opens with the prompt and its attachments ready to edit. Send when ready.
- Use **Branched from** to return to the source message, or reopen either chat in the sidebar. Branching saves a link in local history without running the model or copying image files. Keep the source files with your history.

**Performance.** The first message loads Qwen. Its worker stays available for five minutes of inactivity between text turns. A render can reuse the loaded encoder and releases the process afterward to free GPU memory. The next message loads it again. Text and image requests share the same local queue.

**Recovery.** Unsent instructions, references and selections stay in this tab until you reload or close it. For failed jobs, **Details** shows the error and **Edit request** copies the prompt into Chat. **Retry** is available when the tab still has the original request and its parent is usable. The tab keeps up to 40 requests for retry, excluding variation batches. After a memory error, a smaller retry may be available with its exact dimensions.

## Creative freedom

Open **Image settings** with the sliders button and choose **Creative freedom**. A new chat starts on **Low**. In **Auto** and **New image**, you can choose a level even if the chat already contains images. It applies only when generating a new image from text. The setting is hidden in **Text only** and **Edit**, with attached references, or with an active layout.

| Level | How ChatDiffusion prepares your prompt |
| --- | --- |
| **Low** | Qwen describes the scene directly. This is usually the fastest option. |
| **Medium** | Magic Prompt fills in visual details in one pass. |
| **High** | Magic Prompt first writes a creative brief and then prepares a detailed scene description. This is the original workflow. |

The levels change the description sent to the same 12-step renderer. A higher level can change the composition or invent details. Ordinary chat, reference images, edits, layouts and structured captions use their existing workflows.

To try another level on a text-generated image, open **More** below the result, choose **Regenerate**, select a level and confirm. ChatDiffusion reuses the saved request, resolved prompt, seed, dimensions and LoRA. Use the version arrows in the same chat to compare results or continue from either one. Earlier eligible Ideogram 4.6 images appear as **High**.

## Browse your images

Switch between **Chat** and **Gallery** without losing your chat draft, attachments or scroll position. **By chat** shows the newest matching image from each conversation. **All images** shows every matching result. Searching for a prompt also finds edits made from that image.

Open a thumbnail to inspect or edit the image. The arrows beside the counter move through the visible chats or images. The thumbnail strip shows other matching versions in the same chat. On a phone, tap **Versions** or **Matches** to reveal the strip. **Open in chat** jumps to the selected image in its conversation. When you queue work from Gallery, you can keep browsing or choose **View in chat** to follow progress.

To use a saved image in a new draft, open **Image settings → Response type → Edit** in a chat without an image. Select **Gallery** above the prompt, open a version and choose **Use image**. Your instruction stays in place.

- In the search field, press Down to enter the grid. Navigate with the arrow keys or press Home or End to jump to the first or last result.
- In the editor, Left and Right browse results. With the thumbnail strip focused, they move between versions. In a text field or on a selection, the arrows work within that control.
- Press Esc to close the editor. In Gallery, Esc clears an active search, then returns to Chat on the next press.

## Generate and edit

- **New image.** Pick a resolution in the composer. The three sizes run from smallest to largest, starting at 512 × 512 for a square or 672 × 384 for 16:9. Change the aspect ratio in **Image settings** to see the corresponding sizes. The smallest is selected by default. This browser remembers your last choice. All sizes use 12 sampling steps. [Ideogram 4.6 model](https://github.com/ideogram-oss/ideogram4.6)
- **Edit an upload.** Choose **Edit a photo** and pick a single PNG, JPEG or WebP to open the editor immediately. If you attach or drop an image in Chat, click **Edit** on its thumbnail to select an area before sending your first message. You can also type a whole-image instruction directly in Chat. [Ideogram image editing workflow](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy#workflows)
- **Continue a conversation.** Open it from the sidebar and reply to continue the branch on screen.
- **Edit an earlier image.** Open the image to see its saved prompt. The opened image is image 1. Attach additional references in order and refer to their numbers, for example “Put the girl from image 2 on the crosswalk and replace the car with the bus from image 3.” In a new conversation, the first attachment becomes image 1. Use the version arrows to switch between continuations. Edits to a shared image appear in the branch where you made them. While this page stays open, you can close the editor or browse other images and return to each image’s unfinished draft and selection.
- **Edit part of an image.** Choose **Rectangle** and drag a box, or choose **Brush** and paint the area. Drag inside a rectangle to move it or use its handles to resize it. The brush slider shows the diameter in screen pixels. Each tool remembers its own selection. **Whole image** applies the next edit to the entire picture. Use **Send edit** in the editor to apply the selection.

  To start a rectangle from the keyboard, focus **Rectangle** and press Enter. Use the arrow keys to move the focused box and Shift + arrows to resize it. **Undo** reverses the last adjustment, stroke or **Clear**. With the selection tools or box focused, Ctrl + Z (Command + Z on Mac) also undoes the last change.

  For small details, select the entire feature with a little room around it and describe what to change. Ideogram 4.6 sees a close-up with nearby pixels as image 1, followed by any references you attach. Describe any needed context outside the close-up in your prompt. The app blends the result inside the selection and keeps every pixel outside it unchanged. The output retains the source dimensions. The model can redraw details inside the selection, including a person's likeness.

- **Place objects or lettering.** Open **Image settings**, choose a canvas size and select **Layout**. If there’s already an image in the chat, set **Response type** to **New image** first. Draw a region or choose **Add region**. Select **Object** and describe it, or select **Text** and enter the exact lettering. You can set a color for each region and describe the background. A layout needs at least one region.

  Drag a region to move it, drag a handle to resize it, or choose **Redraw** to replace its bounds. Esc cancels a redraw. With the canvas focused, the arrow keys move the selected region and Shift + arrows resize it. Choose **Apply layout** and send your prompt. The app sends it as an Ideogram structured caption. If a layout is paused, choose **New image** and remove any attached references to use it again.
- **Apply a diffusion LoRA.** Place an Ideogram 4.6 linear LoRA file in `app/models/loras/` and select it under **Image settings → Advanced**. This directory survives a runtime reset. The list refreshes automatically and also includes diffusion adapters in the runtime’s ComfyUI LoRA folder. Include the adapter’s trigger words if it calls for them. The loader supports Diffusers A/B and Comfy up/down linear weights and checks every targeted layer. [Example yarn-art adapter](https://huggingface.co/linoyts/ideogram-4.6-yarn-art-lora)
- **Queue another turn.** Switch conversations or start a new chat while an image renders. Send adds the request to the server queue. The GPU renders one job at a time in submission order. A follow-up to a pending turn uses that turn’s finished image. Reopen the conversation from the sidebar to see progress, including after a page refresh.
- **Track a render.** Each bar segment represents one stage, from starting the renderer to saving the image. Prompt writing shows the number of tokens produced so far. Sampling shows how many of the 12 steps have finished. Elapsed time starts when the job leaves the queue.
- **View an image at full size.** Choose **More** then **Full size** below a Chat result, or choose **Full size** at the top of an open image. At 100%, drag, scroll or use the arrow keys to inspect larger images. Choose **Fit** to return to the editor with your draft and selection intact.
- **Save an image.** Choose **Download** under the result or at the top of an open image. Pick the original PNG or a 2× or 4× copy. If the copy needs upscaling, keep the tab open until the download starts. You can also return later to download a completed copy. The app stores PNGs, uploads and conversation metadata in `backend/outputs`. **Reset** removes the model runtime and keeps this directory.

**Image settings** shows the controls available for the current task. Whole-image edits default to **Original size**. A 480 × 640 image stays 480 × 640. **Standard** targets about 0.8 MP, **Fit source** also avoids enlarging smaller inputs, and **Small** targets about 0.25 MP. For off-grid sizes, the model works on the nearest smaller 32-pixel grid and restores the original dimensions during finishing. Larger canvases and additional references cost more memory. The model accepts up to 4096² output pixels in total, sides from 256 to 8192 pixels, and aspect ratios through 6:1. Its references share a 20,480-token budget. [Inference limits](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md)

With a 5 GiB PyTorch cap on the RTX A4500, 1920 × 1080 and 2496 × 1664 edits both completed with one and three input images. A 2394 × 3000 single-image edit exhausted that budget. The same source, instruction and seed completed on the normal A4500 profile in 9 minutes 21 seconds, with 7.20 GiB peak PyTorch allocation. The renderer checks the combined output and reference token count against the observed failure before writing the edit instruction on the low-memory profile.

## Image tools

Choose **Upscale 2×** under a result to start immediately. The adjacent arrow offers **4×** and lets you switch between saved sizes. These copies stay together in Chat and Gallery. Edits and variations still use the original working image, so viewing an enlarged copy keeps later edits at the same cost. Open **More** for **Expand** and, on eligible images, **Regenerate**. On narrow screens, **Variations** also moves into **More**. You can also open an image in **Gallery** to use the editor tools.

- **Upscale** enlarges the image 2× or 4× on this computer. Install includes [Real-ESRGAN general x4v3](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0). The network enlarges overlapping tiles 4×. The 2× option downsamples the result using Lanczos. Neural upscaling can smooth grain and infer fine details. Use **Compare** on the result to slide between the original and enlarged versions. At **100%**, drag the picture or focus it and use the arrow keys to pan. Hold Shift for larger steps. The output is limited to 8192² pixels in total and 16,384 pixels per side.
- **Variations** queues 2 or 4 new seeds with the same saved description, references, dimensions and LoRA. Choose a thumbnail in the version picker to continue from it. This works on saved full-image renders with a reusable caption, including layouts and edits. Uploads, selection edits, expanded canvases and upscales have no replayable full-image description. **Regenerate** changes the prompt preparation level and holds the seed fixed.
- **Expand** lets you drag edges and corners, enter each margin in pixels, or choose a canvas preset. Describe what to add or leave the prompt empty. The model fills the new space and ChatDiffusion copies the original pixels back into place. Check the join, especially around objects cut off at an edge. The usual Ideogram canvas limits apply to the expanded image.
- **Expand a selection.** Open an image, choose **Rectangle**, draw around what you want to keep and click **Keep selection & expand**. For example, place the rectangle just inside a screenshot’s black borders. The preview and model use only that rectangle. Margins start from its edges. The selected pixels stay identical in the new image, and the original file stays intact. Cancel to adjust the rectangle, or choose **Whole image** to expand the entire source. Sending an ordinary rectangle edit still changes the inside of the selection.

## HTTP API

Use the origin shown in **Open Web UI**. The examples use `http://127.0.0.1:8123` as a placeholder. Chat, generation and edit requests return newline-delimited JSON. Read through the final `done` or `error` event. Image results include `image_id`, `image_url`, `width` and `height`. Diffusion renders also include `seed`.

| Method | Path | Request or response |
| --- | --- | --- |
| POST | `/api/chat` | Send `message`, optional `parent` turn ID, `mode` (`auto`, `chat`, `generate` or `edit`) and uploaded `reference_image_ids`. Optional `width`, `height`, `edit_size`, `seed` and `lora` configure renders. In `edit` mode, `image_id` pins a specific source. |
| POST | `/api/branch` | Send a completed turn ID as `source`. The default `side` of `assistant` includes the reply. Use `user` to start before that prompt and supply your revised message on the next request. Optional `origin` identifies the source chat for the return link. HTTP 201 returns a JSON `item` with `action: "branch"`. Use `item.id` as the next request’s `parent`. |
| POST | `/api/generate` | Send `message` and optional `width`, `height`, `seed`, `layout` and `lora`. The default canvas is 1024 × 1024. |
| POST | `/api/regenerate` | Send a saved text-to-image `image_id` and `creative_freedom`. The server restores the original settings and creates a new image ID. |
| POST | `/api/upscale` | Send `image_id` and `factor` (2 or 4). The result reports `action` as `upscale` and `engine` as `realesrgan`. |
| POST | `/api/expand` | Send `image_id`, `margins` with integer `left`, `top`, `right`, `bottom` pixel counts, and optional `message`. At least one margin must be positive. Optional `selection` specifies `x`, `y`, `width` and `height` in whole source pixels from the top left. Margins are added to the selection size. Brush masks are unsupported. Jobs and history report `edit_method` as `expand` and, for a rectangle, `selection_bounds` as `[left, top, right, bottom]` with exclusive right and bottom edges. |
| POST | `/api/variations` | Send a saved `image_id` where history reports `can_vary`, plus `count` (2 or 4). Always returns HTTP 202. Poll `/api/jobs` for each ID in `items`. Each job records `meta.variation_of`. |
| POST | `/api/upload` | Send raw image bytes, up to 25 MB. Returns `image_id`, `width` and `height` after applying the photo’s orientation. |
| POST | `/api/edit` | Send `message` and the base `image_id`. Set `parent` to its generated image ID to continue a thread. Omit `parent` for a new thread from an upload. Send additional IDs in order as `reference_image_ids`. The single-reference field `reference_image_id` also works. Optional settings include `seed`, `edit_size` and `lora`. |
| GET | `/api/history` | Returns turns in `items` with thread links in `meta.parent`. Text turns contain `reply`. Filter by `image_url` for the gallery. `meta.attachments` records the chat uploads. The numbers in `meta.render_prompt` refer to `init_image` followed by `reference_images` in render order. |
| GET | `/api/image?path=/image/IMAGE_ID.png` | Returns the original PNG. Append `&thumbnail=1` to the result's `image_url` for a JPEG preview up to 560 pixels on its longest side. |
| GET | `/api/health` | Check `backend`, `backend_engine`, and the `chat`, `text_to_image` and `native_edit` flags in `backend_features`. |
| GET | `/api/jobs?after=0` | Returns job updates, a queue instance ID and a cursor. Use the returned cursor as `after` on the next poll. Start again at zero when the instance changes. |

Each `text` event contains the full response so far in `text`. Replace the previous preview. The `done` event includes `id` and `action` (`chat`, `generate`, `edit` or `upscale`). Use that `id` as the next message's `parent`, including after a text reply. Chat results contain `reply` and may include `offer` or `choices` (an ordered array of PNG filenames). To select a choice, send its one-based number as a message to that turn in auto mode.

`/api/chat`, `/api/generate` and `/api/regenerate` accept `creative_freedom` as `low` (default), `medium` or `high`. The field appears on eligible completed images and in history. Regenerations keep the same `meta.parent` and record `meta.regenerated_from`. When the original prompt started a chat, `meta.variant_root` links the alternative back to the original root.

To submit without holding a connection open, send the header `Prefer: respond-async` on a chat, generation, regeneration, upscale, expand or edit request. HTTP 202 returns `job_id` and the queued `item`. Poll `/api/jobs` for the current `reply` and status. Use the queued ID as `parent` for a follow-up. Wait for completion before regenerating.

On `/api/edit`, set `edit_size` to `original` (default), `standard`, `source` or `small`. The job and saved history include the actual dimensions. You can also supply a structured `instruction_caption` as the message. Both render routes accept a `lora` filename from `backend_features.loras` in the health response.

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
const variation = await render("regenerate", { image_id: first.image_id, creative_freedom: "medium" });
console.log(base + variation.image_url);
const edit = await render("edit", {
  message: "Make the teapot blue",
  image_id: first.image_id,
  parent: first.image_id
});
console.log(base + edit.image_url);
const image_id = first.image_id;
console.log(await render("upscale", { image_id, factor: 2 }));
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
variation = render("regenerate", image_id=first["image_id"], creative_freedom="medium")
print(base + variation["image_url"])
edit = render("edit", message="Make the teapot blue",
              image_id=first["image_id"], parent=first["image_id"])
print(base + edit["image_url"])
image_id = first["image_id"]
print(render("upscale", image_id=image_id, factor=2))
print(render("expand", image_id=image_id, selection=dict(x=16, y=0, width=992, height=1024),
             margins=dict(left=128, top=0, right=128, bottom=0)))
batch = requests.post(base + "/api/variations", json=dict(image_id=image_id, count=2))
batch.raise_for_status()
print([item["id"] for item in batch.json()["items"]])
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
curl -N -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","creative_freedom":"medium"}' http://127.0.0.1:8123/api/regenerate
curl -N -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","parent":"IMAGE_ID","message":"Make the teapot blue"}' http://127.0.0.1:8123/api/edit
curl -N -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","factor":2}' http://127.0.0.1:8123/api/upscale
curl -N -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","selection":{"x":16,"y":0,"width":992,"height":1024},"margins":{"left":128,"top":0,"right":128,"bottom":0}}' http://127.0.0.1:8123/api/expand
curl -H 'Content-Type: application/json' -d '{"image_id":"IMAGE_ID","count":2}' http://127.0.0.1:8123/api/variations
curl http://127.0.0.1:8123/api/jobs
curl --data-binary @reference.png http://127.0.0.1:8123/api/upload
```
