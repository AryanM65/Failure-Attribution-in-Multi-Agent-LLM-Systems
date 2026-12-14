To  
Prof. João Gama  
Editor-in-Chief  
International Journal of Data Science and Analytics


Subject: Submission of manuscript to the Regular stream


Dear Prof. Gama,

I am submitting the manuscript "Failure attribution in LLM-based multi-agent systems: an audit of AEGIS-Bench and transfer to natural failures" for consideration as a Regular paper in the International Journal of Data Science and Analytics.

When a team of LLM agents fails, failure attribution asks which agent caused the failure and what kind of mistake it made. Most recent work trains and tests on AEGIS-Bench, a large benchmark of injected failures. Our manuscript is a reproducible evaluation study of that benchmark, and its main findings are:

- 123 of the 600 test conversations are verbatim copies of training records. Removing them costs a fixed model 6.1 to 9.2 pair micro-F1 points. The benchmark's authors have since confirmed these duplicates in a corrected release, and we re-evaluate on the clean subset they published.
- A model that never reads the conversation beats several published results, which shows how much of the benchmark can be solved from shortcut cues.
- Under one protocol, we compare our models with eight standard methods: five multi-label learners, Isolation Forest, a random-walk root-cause ranker, and StepFinder (KDD 2026). We also compare three label-shift estimators.
- No model family transfers to natural failures (Who&When). We explain why label-shift correction fails: calibration breaks across the shift.

We believe the paper fits the journal's Regular stream for original and reproducible experimental findings. All code, result files, logs and predictions are public and archived on Zenodo.

My co-authors and I confirm that the work is original, has not been published previously, and is not under consideration elsewhere. All authors have read and approved the manuscript and agree to its submission. We have no competing interests to declare.

Sincerely,

Aryan Mahajan (corresponding author)  
On behalf of Yogesh Kumar, Shubham Yadav and Dr. Savita Yadav  
Department of Computer Science and Engineering  
Netaji Subhas University of Technology  
New Delhi 110078, India  
aryan.mahajan.ug23@nsut.ac.in
