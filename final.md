# Final summary: SmartScribe

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the code, the README and the commit history in this repo.

## 1. Summary

- **What it does:** Turns audio or video (a file or a YouTube link) into a text transcript. Then it writes meeting minutes or translates the transcript into another language.
- **Models:** Faster-Whisper for speech to text. A choice of 5 small open language models for minutes and translation.
- **App:** A Gradio web page, also published as a Hugging Face Space ([itsasutosha/SmartScribe](https://huggingface.co/spaces/itsasutosha/SmartScribe)).
- **Context:** The notebook name says it was my 7th-semester project.
- **Type of project:** An AI application. I did not train a model. I used pre-trained models with prompts.

## 2. Final algorithm and model

| Job | Model |
|---|---|
| Speech to text | Faster-Whisper, "medium" size (a faster version of OpenAI Whisper) |
| Meeting minutes and translation | 1 of: Llama 3.2 3B Instruct, Phi-4 mini Instruct, Qwen3 4B Instruct, DeepSeek-R1 Distill Qwen 1.5B, Gemma 3 4B IT |
| Memory saving | 4-bit quantization with bitsandbytes. The weights use fewer bits, so a 3B to 4B model fits on a small GPU. |

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | An audio or video file (MP3, WAV, M4A and more) or a YouTube link, a model choice, and a target language for translation. |
| **Output 1** | The transcript. |
| **Output 2** | Meeting minutes in Markdown: summary, participants, date, key points, takeaways, and action items with owners. |
| **Output 3** | The transcript translated into the chosen language. |

## 4. Libraries and frameworks

- Python, PyTorch, Hugging Face Transformers, bitsandbytes, Accelerate
- faster-whisper, openai-whisper, Silero VAD (finds the parts with speech; used in the notebook)
- yt-dlp (YouTube download), pydub and ffmpeg (audio conversion)
- pycountry (checks the language name), Gradio (web page), Hugging Face Hub and Spaces

## 5. Pipeline

1. If the input is a YouTube link, download the audio with yt-dlp.
2. Convert the audio to WAV.
3. Transcribe it with Faster-Whisper (GPU if present).
4. Build a prompt: a fixed system prompt for minutes (or translation) plus the transcript.
5. Load the chosen language model in 4-bit and generate up to 5,000 new tokens.
6. Clean the model output (remove chat markers and extra text).
7. Show the result on the Gradio page.

## 6. What I tried

| What I tried | Result | What it taught me |
|---|---|---|
| 5 different small open models | All 5 run in the app | Each model family needs its own chat format. Gemma needs a separate function. |
| 4-bit loading | The models fit in small GPU memory | Quantization makes local models practical. |
| Language check with pycountry | Rejects unknown languages | Check user input before a slow model run. |
| Quality comparison of the 5 models | Not measured | No score exists. |

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| The models added chat markers and extra lines ("Here's an edited version:") to the translation. | Strip the markers and the extra text after generation. |
| YouTube blocks some downloads from a server. | Give yt-dlp a cookies file from the `YOUTUBE_COOKIES` setting (`setup_cookies`). |
| GPU memory fills up after a few runs. | Free the model and clear the GPU cache after each run. |
| Invalid language names. | Validate the name or code with pycountry. |

## 8. My own contribution

All code commits in this repo are mine. 2 commits came from the GitHub Copilot agent: they only added an "About" section to the README. If this was a team college project, the team split is not recorded in the repo.

## 9. Impact and results

| Result | Value | Source |
|---|---|---|
| Live demo | Hugging Face Space [itsasutosha/SmartScribe](https://huggingface.co/spaces/itsasutosha/SmartScribe) | [README.md](README.md) |
| Transcript accuracy (word error rate) | Not measured | - |
| Grade or award | Not recorded in the repo | - |

## 10. Lessons learned

- Small open models with 4-bit loading can do useful work on 1 GPU.
- Each model family needs its own prompt format and output clean-up.
- Measure quality (for example, word error rate) before I compare models.
- Clear GPU memory between model runs.
