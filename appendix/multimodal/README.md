# Module 15: Multimodal
> **Why this matters:** The world isn't text-only. Multimodal LLMs let you analyze images, generate visuals, transcribe audio, and build voice interfaces — expanding what LLM apps can do.

## Learning Objectives
- Use vision APIs for image analysis, OCR, and document understanding
- Generate images with GPT Image and understand prompt engineering for images
- Transcribe audio and turn text into speech
- Build multimodal RAG systems that combine text and images
- Understand video generation and voice agents
- Know when multimodal is worth the extra cost

---

## What is Multimodal?

Most LLM apps use text-in, text-out. Multimodal LLMs extend this to:
- **Vision**: Image + text -> text (describe, analyze, OCR, extract data)
- **Generation**: Text -> image (GPT Image, Stable Diffusion, Flux)
- **Video**: Text -> video (Gemini Omni Flash)
- **Audio**: Audio -> text (transcription), Text -> audio (TTS, Realtime API)
- **Multimodal RAG**: Retrieve images + text, reason over both

---

## 1. Vision APIs — Analyzing Images

### OpenAI Vision

```python
from openai import OpenAI

client = OpenAI()

# Analyze an image from URL
response = client.chat.completions.create(
    model="gpt-6-luna",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image? Describe it in detail."},
            {"type": "image_url", "image_url": {
                "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/1200px-Cat03.jpg"
            }}
        ]
    }],
    max_completion_tokens=500,
)
print(response.choices[0].message.content)
```

### Analyzing Local Images (Base64)

```python
import base64
from pathlib import Path

def encode_image(path):
    return base64.b64encode(Path(path).read_bytes()).decode()

response = client.chat.completions.create(
    model="gpt-6-luna",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Extract all text from this screenshot."},
            {"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{encode_image('screenshot.png')}",
                "detail": "high"  # "low" for faster/cheaper, "high" for dense images
            }}
        ]
    }],
)
```

### Claude Vision

```python
import anthropic

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-sonnet-5",
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image", "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": encode_image("photo.jpg"),
            }},
            {"type": "text", "text": "What do you see?"}
        ]
    }]
)
```

### Vision Use Cases

| Use Case | Example Prompt | Best Model |
|----------|---------------|------------|
| **OCR** | "Extract all text from this image" | A small model first |
| **Document parsing** | "Extract the table as JSON" | Standard tier |
| **UI analysis** | "List all buttons and their labels" | Standard tier |
| **Chart reading** | "What are the values in this chart?" | Standard tier; check the numbers |
| **Medical imaging** | "Describe any abnormalities" | Specialized models |
| **Code from screenshots** | "Generate HTML/CSS for this UI" | Standard or large tier |

### Detail Parameter

| Detail | Cost | Best For |
|--------|------|----------|
| `auto` | Varies | Default, let model decide |
| `low` | Cheap | Thumbnails, simple images |
| `high` | Expensive | Dense text, detailed analysis |

---

## 2. Image Generation

### GPT Image

```python
import base64

response = client.images.generate(
    model="gpt-image-2.6-flare",   # fast; "gpt-image-2.6-sunburst" for detailed work
    prompt="A serene Japanese garden with a wooden bridge over a koi pond, watercolor style",
    size="1024x1024",
)

# The image comes back base64-encoded, not as a URL.
with open("garden.png", "wb") as f:
    f.write(base64.b64decode(response.data[0].b64_json))
```

> DALL-E 3 was removed from the API on 12 May 2026. Code that reads
> `response.data[0].url` was written for it and needs this change too.

### Prompt Engineering for Images

| Element | Examples | Impact |
|---------|---------|--------|
| **Style** | "watercolor", "photorealistic", "pixel art", "oil painting" | Major |
| **Composition** | "close-up", "wide angle", "bird's eye view", "macro" | Major |
| **Lighting** | "golden hour", "dramatic lighting", "soft diffused" | Major |
| **Subject** | Be specific: "a tabby cat" not just "a cat" | Major |
| **Background** | "on a wooden table", "in a forest", "studio backdrop" | Medium |
| **Artist reference** | "in the style of Monet", "Studio Ghibli" | Medium |
| **Quality modifiers** | "highly detailed", "4K", "professional" | Minor |

### Image Generation Platforms

| Platform | Quality | Speed | Cost | Best For |
|----------|---------|-------|------|----------|
| GPT Image | Very High | Medium | Per token | General purpose, editing |
| Stable Diffusion | High | Fast | Free (local) | Customization, fine-tuning |
| Flux | Very High | Medium | Varies | Photorealism |
| Midjourney | Very High | Medium | $10-60/mo | Artistic quality |

---

## 3. Video Generation

Hosted video models come and go quickly. OpenAI discontinued the Sora API on
24 September 2026 with no direct replacement, and Google has shut down Veo 3.1 in the
Gemini API. Google's current model for clips is Gemini Omni Flash:

```python
import base64
from google import genai

video_client = genai.Client()   # reads GEMINI_API_KEY

interaction = video_client.interactions.create(
    model="gemini-omni-1.2-flash",
    input="A timelapse of a flower blooming in a garden, cinematic lighting",
)
with open("flower.mp4", "wb") as f:
    f.write(base64.b64decode(interaction.output_video.data))
```

Put a video provider behind your own interface, so that replacing it is one change.

### Video Generation Best Practices

| Element | Examples |
|---------|---------|
| **Motion** | "camera slowly pans left", "person walks toward camera" |
| **Temporal** | "first X happens, then Y" |
| **Style** | "cinematic", "documentary", "animation", "stop-motion" |
| **Duration** | Be specific about length if possible |

### When to Use Video Generation

| Use Case | Worth It? | Why |
|----------|-----------|-----|
| Marketing/social media | Yes | Fast, cheap, no filming needed |
| Concept visualization | Yes | Show ideas without storyboarding |
| Training material | Maybe | Quality varies; review needed |
| Production film | No | Need human direction and control |

---

## 4. Audio — Transcription and Speech

### Transcribe a Recording

```python
with open("recording.mp3", "rb") as f:
    transcript = client.audio.transcriptions.create(model="gpt-transcribe", file=f)

print(transcript.text)
```

Files can be up to 25 MB. For a microphone or a call, use the
[Realtime transcription](https://developers.openai.com/api/docs/guides/realtime-transcription)
API instead.

> **Moving off Whisper:** `whisper-1` and the `gpt-4o-transcribe` models shut down on <!-- historical-exception -->
> 26 February 2027. OpenAI's own examples for word timestamps, speaker labels and
> `srt`/`vtt` subtitles still use the retiring models. If you need those, run the
> open-source [Whisper](https://github.com/openai/whisper) weights yourself.

### Speaker Diarization

```python
# Who spoke when: a separate open-source model that runs beside transcription.
from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
diarization = pipeline("recording.mp3")

for turn, _, speaker in diarization.itertracks(yield_label=True):
    print(f"[{turn.start:.1f}s -> {turn.end:.1f}s] {speaker}")
```

### Text-to-Speech

OpenAI's `/v1/audio/speech` models (`tts-1`, `tts-1-hd` and the mini TTS model) shut <!-- historical-exception -->
down on 6 January 2027. Its replacement is a speech-to-speech model on the Realtime API,
which is a different kind of integration. For plain text in and a file out, use a
dedicated speech model such as Google's:

```python
import base64
from google import genai

speech_client = genai.Client(http_options={"api_version": "v1beta"})

interaction = speech_client.interactions.create(
    model="gemini-3.8-flash-tts",
    input=[{"type": "user_input", "content": [
        {"type": "text", "text": "Welcome to the LLM Engineering course!"},
    ]}],
    response_format={"type": "audio"},
    generation_config={"speech_config": [{"voice": "Kore"}]},
)
with open("welcome.wav", "wb") as f:
    f.write(base64.b64decode(interaction.output_audio.data))
```

---

## 5. Realtime Audio (Voice Agents)

OpenAI's Realtime API enables voice-based agent interactions with low latency:

```python
# Voice agents use WebSocket connection for real-time audio
# See OpenAI Realtime API docs for full implementation

# Key capabilities:
# - Sub-second voice-to-voice latency
# - Tool calling during voice conversations
# - Voice activity detection (VAD)
# - Interruption handling (user can interrupt)
# - Multiple voice options
```

### Voice Agent Architecture

```
Microphone -> VAD -> STT -> LLM -> TTS -> Speaker
                |                |
                +--- Tool Use ---+
                     (weather, search, etc.)
```

### When to Use Voice Agents

| Use Case | Worth It | Why |
|----------|----------|-----|
| Customer support | Yes | Natural, hands-free |
| Accessibility | Yes | Essential for visually impaired |
| Real-time translation | Yes | Low-latency requirement |
| Content creation | Maybe | TTS quality varies |
| Simple Q&A | No | Text is faster |

---

## 6. Multimodal RAG

Traditional RAG retrieves text chunks. Multimodal RAG adds image retrieval:

```
User Query
    |
    v
[Query Understanding] --> Text query? Image query? Both?
    |
    +--> [Text Embedding] --> Text Vector DB --> Text chunks
    |
    +--> [CLIP Embedding] --> Image Vector DB --> Image chunks
    |
    v
[Context Assembly] --> Combine text + image context
    |
    v
[Multimodal LLM] --> any vision model, with both text and images
```

### CLIP for Image Embeddings

```python
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def embed_image(image_path):
    image = Image.open(image_path)
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        return model.get_image_features(**inputs)[0].tolist()

def embed_text(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        return model.get_text_features(**inputs)[0].tolist()
```

### Multimodal RAG Workflow

```python
# 1. Index: store both text and images
def index_documents(docs_with_images):
    for doc, images in docs_with_images:
        # Store text embedding
        text_emb = embed_text(doc["text"])
        vector_db.add(text_emb, {"type": "text", "content": doc["text"]})

        # Store image embeddings
        for img_path in images:
            img_emb = embed_image(img_path)
            vector_db.add(img_emb, {"type": "image", "path": img_path})

# 2. Query: find relevant text AND images
def multimodal_search(query, top_k=3):
    query_emb = embed_text(query)
    results = vector_db.search(query_emb, top_k=top_k)
    return results

# 3. Generate: feed both to multimodal LLM
def multimodal_rag(query):
    results = multimodal_search(query)
    # Build context with text and image references
    context = build_context(results)
    return llm_with_vision(query, context)
```

---

## 7. Document AI — Parsing Complex Documents

### Table Extraction

```python
# Use vision to extract tables from images/PDFs
response = client.chat.completions.create(
    model="gpt-6-luna",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Extract this table as JSON with column headers."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{table_image}"}}
        ]
    }],
    response_format={"type": "json_object"},
)
```

### PDF Parsing Pipeline

```
PDF -> Page Images -> Vision API -> Structured Data
         |
         +-> OCR (if text layer exists)
         |
         +-> Table Detection -> Table Extraction
         |
         +-> Chart Detection -> Chart Analysis
```

---

## 8. Cost Analysis

Images bill as input tokens, and the count depends on the model, the image size and the
`detail` setting. A table of prices would be wrong within months, so measure your own:

```python
response = client.responses.create(
    model="gpt-6-luna",
    input=[{"role": "user", "content": [
        {"type": "input_text", "text": "What is this?"},
        {"type": "input_image", "image_url": IMAGE_URL, "detail": "low"},
    ]}],
)
print(response.usage.input_tokens)   # multiply by the model's input price
```

Run it at `low` and at `high` on one of your real images, then multiply by your monthly
volume. Current prices for each model are in [`llm/models.json`](../../llm/models.json).

### Cost Optimization Tips

| Technique | Savings |
|-----------|---------|
| Use `detail: "low"` for simple images | 90% |
| Cache image analysis results | 50-80% |
| Batch similar images | 20-40% |
| Use smaller models for OCR | 70% |

---

## When to Use Multimodal

| Scenario | Worth it? | Why |
|----------|-----------|-----|
| Extracting text from PDFs/screenshots | Yes | Vision APIs excel at OCR |
| Describing products from photos | Yes | More accurate than manual tagging |
| Analyzing charts/graphs | Yes | LLMs can read visual data |
| Generating marketing images | Maybe | Quality varies; human review needed |
| Generating marketing videos | Emerging | Improving rapidly |
| Voice-based agent interfaces | Yes | Realtime API enables low-latency voice UX |
| Real-time video analysis | Expensive | Cost scales with frame count |
| Document parsing (tables, forms) | Yes | Much more reliable than rule-based OCR |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Vision API can't read text in image | Use detail: "high" for dense images |
| Image generation produces poor results | Be specific about style, composition, lighting |
| Transcription is inaccurate | Clean up the audio; split long recordings at silences |
| Audio file too large | Compress with ffmpeg; split into chunks |
| CLIP retrieval returns wrong images | Try larger CLIP model; add metadata filtering |
| Video generation produces artifacts | Simplify prompt; describe motion clearly |
| Voice agent has high latency | Use streaming; reduce context length |

## Resources

- [OpenAI Vision Guide](https://platform.openai.com/docs/guides/vision) — image analysis
- [OpenAI Realtime API](https://platform.openai.com/docs/guides/realtime) — voice agents
- [Anthropic Vision Docs](https://docs.anthropic.com/en/docs/build-with-claude/vision) — Claude vision
- [CLIP Paper](https://arxiv.org/abs/2103.00020) — image-text embeddings
- [Whisper](https://github.com/openai/whisper) — speech recognition
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) — speaker diarization

## Exercises

1. **Screenshot to Code**: Take a UI screenshot, send it to a vision model, ask for HTML/CSS. How close is the output?
2. **Receipt Parser**: Build a function that takes a receipt photo and extracts: store, date, items, total.
3. **Image RAG**: Build a 10-image library with CLIP. Retrieve relevant images for text queries.
4. **Cost Comparison**: Run same analysis with text-only vs vision API. Compare quality and cost.
5. **Multimodal Pipeline**: (1) Transcribe a recording, (2) summarize it, (3) generate an illustration.
6. **Table Extraction**: Extract a table from a photo. Convert to pandas DataFrame.
7. **Voice Agent**: Build a simple voice agent that responds to weather queries.

---

**Multimodal is the future — every LLM app will eventually handle more than just text.**
