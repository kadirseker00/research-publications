# A deep learning approach using transfer learning on ECG images validated with real-world clinical data for arrhythmia detection

Ömer Yıldız, Abdulkadir Şeker (2026). *Biomedical Signal Processing and Control · 126 · Art. 110897*.

[Publication](https://doi.org/10.1016/j.bspc.2026.110897) · [Web page](https://kadirseker00.github.io/research-publications/ecg-arrhythmia/) · [BibTeX](CITATION.bib) · [Citation File Format](CITATION.cff)

[Synthetic split demo](https://github.com/kadirseker00/research-publications/blob/main/docs/ecg-arrhythmia/split_demo.py)

## Can segments from the same ECG recording appear in both training and test sets?

The study examines transfer learning for arrhythmia detection on ECG images. The example below illustrates one evaluation choice: splitting individual segments can put the same recording on both sides. Grouping by recording ID prevents this overlap. If a person has multiple recordings, a patient identifier is needed to check patient separation.

Run the independent Python example with scikit-learn installed. It creates 120 synthetic labels and compares a sequential split within each class with GroupShuffleSplit. It contains no ECG signals, clinical records, trained model or paper results.
