# Match downloads

Log in to Hugging Face and accept the conditions on the [dataset page](https://huggingface.co/datasets/atomscott/soccertrack-v2) first. Data is SoccerTrack v2, CC BY 4.0.

| Match | Events | 1st half | 2nd half | Size |
| --- | --- | --- | --- | --- |
| 117092 | [events](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/bas/117092/117092_12_class_events.json?download=true) | [1st](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/117092/117092_1st.json?download=true) | [2nd](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/117092/117092_2nd.json?download=true) | 5.4 GB |
| 118575 | [events](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/bas/118575/118575_12_class_events.json?download=true) | [1st](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/118575/118575_1st.json?download=true) | [2nd](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/118575/118575_2nd.json?download=true) | 5.8 GB |
| 118576 | [events](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/bas/118576/118576_12_class_events.json?download=true) | [1st](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/118576/118576_1st.json?download=true) | [2nd](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/118576/118576_2nd.json?download=true) | 5.8 GB |
| 118577 | [events](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/bas/118577/118577_12_class_events.json?download=true) | [1st](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/118577/118577_1st.json?download=true) | [2nd](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/118577/118577_2nd.json?download=true) | 5.8 GB |
| 118578 | [events](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/bas/118578/118578_12_class_events.json?download=true) | [1st](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/118578/118578_1st.json?download=true) | [2nd](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/118578/118578_2nd.json?download=true) | 5.6 GB |
| 128058 | [events](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/bas/128058/128058_12_class_events.json?download=true) | [1st](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/128058/128058_1st.json?download=true) | [2nd](https://huggingface.co/datasets/atomscott/soccertrack-v2/resolve/main/gsr/128058/128058_2nd.json?download=true) | 5.5 GB |

All six: 33.9 GB. The five new ones: 28.5 GB. No videos, `ball/` or `raw/` needed.

117092 is the match you started with. Skip it if you already have its files or its CSV.

## Terminal (recommended)

Run from the project root. Files land in `data/soccertrack/`, which git ignores.

```bash
pip install -U huggingface_hub
hf auth login
for id in 118575 118576 118577 118578 128058; do
  hf download atomscott/soccertrack-v2 --repo-type dataset \
    --include "bas/$id/*" "gsr/$id/*" --local-dir data/soccertrack
done
```

Short on disk? Put one or two ids in the loop, run the CSV prompt, then repeat.

## Browser

Move downloaded files into `data/soccertrack/` before any `git add`.