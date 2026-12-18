# Datasets used by the evaluation

`evals/run.py` downloads these into `evals/data/`, which git ignores. No audio from them is committed
or redistributed here: only the scores are.

| Set | Source | Licence |
|---|---|---|
| FLEURS `en_us`, `cmn_hans_cn`, `fil_ph`, test split | `https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/{code}/test.tsv` and `.../data/{code}/audio/test.tar.gz` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| AMI headset-mix audio | `https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{meeting}/audio/{meeting}.Mix-Headset.wav` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| AMI reference speaker times | `https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/2509d8933721023fab4def2618aabd5c28eb82e9/only_words/rttms/test/{meeting}.rttm` | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) (derived from the AMI annotations, CC BY 4.0) |

## What is taken

- **FLEURS**: for English, Mandarin and Filipino (Tagalog), the first clips of the test split in
  archive order, one reading per sentence, with their reference text (`raw_transcription`). The quick
  run takes 3 per language and the full run 100. The clips are joined, with silence between them,
  into longer recordings. For code-switching, an English clip and a Mandarin or Filipino clip are
  trimmed of silence at the ends and joined into one item.
- **AMI Meeting Corpus**: whole meetings from the standard test split (series ES2004, IS1009, TS3003
  and EN2002), as the single mixed headset channel. The quick run uses the first four minutes of two
  meetings.
- **AMI-diarization-setup**: the `only_words` reference RTTM of each of those meetings.

## Attribution

- FLEURS: Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of
  Speech", 2022. Published by Google under CC BY 4.0.
- AMI Meeting Corpus: Carletta et al., "The AMI Meeting Corpus: A Pre-announcement", 2005. Published
  by the AMI Consortium under CC BY 4.0.
- AMI-diarization-setup: Brno University of Technology, Speech@FIT (BUTSpeechFIT), under Apache-2.0.

## A caveat on the meeting scores

The pyannote segmentation model the app uses was trained partly on AMI's training split. The test
meetings used here are held out from that training, but they share the rooms and recording setup, so
other audio will likely score worse than these numbers.
