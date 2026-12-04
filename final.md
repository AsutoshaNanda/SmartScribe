# Final summary: SmartScribe

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the code, the README and the commit history in this repo.

## 1. Summary

- **What it does:** Turns audio or video (a file or a YouTube link) into a text transcript. Then it writes meeting minutes or translates the transcript into another language.
- **Models:** Faster-Whisper for speech to text. A choice of 5 small open language models for minutes and translation.
- **App:** A Gradio web page, also published as a Hugging Face Space ([itsasutosha/SmartScribe](https://huggingface.co/spaces/itsasutosha/SmartScribe)).
- **Context:** My 7th-semester college project.
- **Type of project:** An AI application. I did not train a model. I used pre-trained models with prompts.

## Words used in this file

| Word | Meaning |
|---|---|
| **Transcript** | The spoken words of a recording, written as text. |
| **Whisper / Faster-Whisper** | OpenAI's speech-to-text model, and a faster version of it. |
| **Language model** | A model that writes text from a prompt. |
| **Prompt** | The instructions and the text that the model reads. |
| **Token** | A small piece of text (about 3/4 of a word) that a model reads or writes. |
| **4-bit loading** | The model stores each weight with 4 bits, so it needs about 1/4 of the memory. |
| **Word error rate** | The share of words that a transcript gets wrong. Lower is better. |

## 2. Final algorithm and model

| Job | Model |
|---|---|
| Speech to text | Faster-Whisper, "medium" size |
| Meeting minutes and translation | 1 of: Llama 3.2 3B Instruct, Phi-4 mini Instruct, Qwen3 4B Instruct, DeepSeek-R1 Distill Qwen 1.5B, Gemma 3 4B IT |
| Memory saving | 4-bit loading with bitsandbytes, so a 3B to 4B model fits on a small GPU |

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | An audio or video file (MP3, WAV, M4A, and more) or a YouTube link, a model choice, and a target language for translation. |
| **Output 1** | The transcript. |
| **Output 2** | Meeting minutes in Markdown: summary, participants, date, key points, takeaways, and action items with owners. |
| **Output 3** | The transcript translated into the chosen language. |

**1 example (the flow for 1 request).** Input: a YouTube link of a team meeting, the model "Llama 3.2 3B", and the task "minutes". The app downloads the audio, changes it to WAV, and Faster-Whisper writes the transcript. The app puts a fixed minutes prompt and the transcript into Llama, which writes up to 5,000 new tokens. The output is a Markdown page with the headings above, for example an action item "Send the budget draft (owner: team lead, due: Friday)" (made-up text).

## 4. Libraries and frameworks

- Python, PyTorch, Hugging Face Transformers, bitsandbytes, Accelerate
- faster-whisper, openai-whisper, Silero VAD (finds the parts with speech; used in the notebook)
- yt-dlp (YouTube download), pydub and ffmpeg (audio conversion)
- pycountry (checks the language name), Gradio (web page), Hugging Face Hub and Spaces

## 5. Pipeline

1. If the input is a YouTube link, download the audio with yt-dlp.
2. Change the audio to WAV.
3. Transcribe it with Faster-Whisper (on the GPU if there is one).
4. Build a prompt: a fixed system prompt for minutes (or translation) plus the transcript.
5. Load the chosen language model in 4-bit and generate up to 5,000 new tokens.
6. Clean the model output (remove chat markers and extra text).
7. Show the result on the Gradio page.

## 6. How I checked the app

- **Manual runs:** The app runs with all 5 models. I checked the results by reading them.
- **Input check:** pycountry rejects an unknown language name before the slow model run.
- **Not measured:** The transcript quality (word error rate) and the quality of the minutes. So I cannot say which of the 5 models is best.
- **No tests** in the repo.

## 7. What I tried

| What I tried | What it is | Result | What I learned |
|---|---|---|---|
| 5 small open models | Llama, Phi, Qwen, DeepSeek, and Gemma, all at 1.5B to 4B size | All 5 run in the app | Each model family needs its own chat format. Gemma needs a separate function. |
| 4-bit loading | Store the weights with fewer bits | The models fit in small GPU memory | 4-bit loading makes local models practical. |
| Language check | Check the language name with pycountry first | Unknown languages are rejected | Check user input before a slow model run. |

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| The models added chat markers and extra lines ("Here's an edited version:") to the translation. | Strip the markers and the extra text after generation. |
| YouTube blocks some downloads from a server. | Give yt-dlp a cookies file from the `YOUTUBE_COOKIES` setting. |
| GPU memory fills up after a few runs. | Free the model and clear the GPU cache after each run. |
| Invalid language names. | Check the name or code with pycountry. |

## 9. How to repeat the result

| Item | What the repo has |
|---|---|
| Library versions | `requirements.txt` lists the libraries, but with no versions. A new install can get newer versions. |
| Model settings | Faster-Whisper "medium", up to 5,000 new tokens. The code sets no sampling settings and no seed, so each model uses its own defaults, and 2 runs can give different text. |
| Tests | No tests. |
| How to run | `pip install -r requirements.txt`, then `python app.py`. A GPU is needed for 4-bit loading. Some models need a Hugging Face access token. |

## 10. Impact and results

| Result | Value | Source |
|---|---|---|
| Live demo | Hugging Face Space [itsasutosha/SmartScribe](https://huggingface.co/spaces/itsasutosha/SmartScribe) | [README.md](README.md) |
| Models in the app | 5 language models, 1 speech-to-text model | [app.py](app.py) |

## 11. Lessons learned

- Small open models with 4-bit loading can do useful work on 1 GPU.
- Each model family needs its own prompt format and output clean-up.
- Measure quality (for example, word error rate) before I compare models.
- Clear GPU memory between model runs.
- Pin library versions and set a seed, so the results can be made again.
