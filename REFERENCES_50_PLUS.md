# 📚 Research References for PPG SSL + MDI Publication
## Project: PPG Digital Twin Vasculature — Self-Supervised Multi-Task Learning
**Total References: 55 | Organized into 9 Thematic Sections**

---

## SECTION 1: Datasets Used in This Study
> Core papers that introduced or describe the exact datasets used in this project

**[1]** Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018).
**Introducing WESAD, a multimodal dataset for wearable stress and affect detection.**
*Proceedings of the 20th ACM International Conference on Multimodal Interaction (ICMI 2018)*, 400–408.
https://doi.org/10.1145/3242969.3242985

**[2]** Reiss, A., Indlekofer, I., Schmidt, P., & Van Laerhoven, K. (2019).
**Deep PPG: Large-scale heart rate estimation with convolutional neural networks.**
*Sensors*, 19(14), 3079. *(PPG-DaLiA Dataset)*
https://doi.org/10.3390/s19143079

**[3]** Pimentel, M. A. F., Johnson, A. E. W., Charlton, P. H., Birrenkott, D., Watkinson, P. J., Tarassenko, L., & Clifton, D. A. (2017).
**Toward a robust estimation of respiratory rate from pulse oximeters.**
*IEEE Transactions on Biomedical Engineering*, 64(8), 1914–1923. *(BIDMC Dataset)*
https://doi.org/10.1109/TBME.2016.2613124

**[4]** Lee, H. C., Park, Y., Yoon, S. B., Yang, S. M., Park, D., & Jung, C. W. (2022).
**VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients.**
*Scientific Data*, 9(1), 279.
https://doi.org/10.1038/s41597-022-01411-5

**[5]** Moody, B., Moody, G., Villarroel, M., Clifford, G., & Silva, I. (2020).
**MIMIC-III Waveform Database.**
*PhysioNet.* https://doi.org/10.13026/c2607m

---

## SECTION 2: Self-Supervised Learning (SSL) for Biosignals
> Foundational SSL methods and their application to physiological time-series data

**[6]** Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020).
**A simple framework for contrastive learning of visual representations (SimCLR).**
*Proceedings of the 37th International Conference on Machine Learning (ICML 2020)*, 1597–1607.
https://arxiv.org/abs/2002.05709

**[7]** He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020).
**Momentum contrast for unsupervised visual representation learning (MoCo).**
*IEEE/CVF CVPR 2020*, 9729–9738.
https://doi.org/10.1109/CVPR42600.2020.00975

**[8]** He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022).
**Masked autoencoders are scalable vision learners.**
*IEEE/CVF CVPR 2022*, 16000–16009.
https://arxiv.org/abs/2111.06377

**[9]** Sarkar, P., & Etemad, A. (2020).
**Self-supervised ECG representation learning for emotion recognition.**
*IEEE Transactions on Affective Computing*, 13(3), 1541–1554.
https://doi.org/10.1109/TAFFC.2020.3014842

**[10]** Kiyasseh, D., Zhu, T., & Clifton, D. A. (2021).
**CLOCS: Contrastive learning of cardiac signals across space, time, and patients.**
*Proceedings of the 38th International Conference on Machine Learning (ICML 2021)*, 5606–5615.
https://arxiv.org/abs/2005.13249

**[11]** Mohsenvand, M. N., Izadi, M. R., & Maes, P. (2020).
**Contrastive representation learning for electroencephalogram classification.**
*Machine Learning for Health (ML4H) Workshop, NeurIPS 2020.*
https://arxiv.org/abs/2010.01090

**[12]** Zhang, X., Zhao, Z., Tsilifis, P., & Kim, B. (2022).
**Self-supervised contrastive pre-training for time series via time-frequency consistency.**
*NeurIPS 2022.*
https://arxiv.org/abs/2206.08496

**[13]** Gopal, S., Yang, Y., Ghai, B., Katariya, S., & Nath, S. (2021).
**3KG: Contrastive learning of 12-lead electrocardiograms using physiologically-inspired augmentations.**
*Machine Learning for Health (ML4H) Workshop, NeurIPS 2021.*
https://arxiv.org/abs/2106.04452

**[14]** Grill, J. B., Strub, F., Altché, F., Tallec, C., Richemond, P., Buchatskaya, E., & Valko, M. (2020).
**Bootstrap your own latent (BYOL): A new approach to self-supervised learning.**
*NeurIPS 2020*, 33, 21271–21284.
https://arxiv.org/abs/2006.07733

**[15]** Eldele, E., Ragab, M., Chen, Z., Wu, M., Kwoh, C. K., Li, X., & Guan, C. (2021).
**Time-series representation learning via temporal and contextual contrasting.**
*Proceedings of IJCAI 2021*, 2352–2359.
https://arxiv.org/abs/2106.14112

---

## SECTION 3: Deep Learning Architectures for PPG and Time-Series
> Key papers on the neural network architectures used in your model comparison

**[16]** He, K., Zhang, X., Ren, S., & Sun, J. (2016).
**Deep residual learning for image recognition.**
*IEEE CVPR 2016*, 770–778.
https://doi.org/10.1109/CVPR.2016.90

**[17]** Hochreiter, S., & Schmidhuber, J. (1997).
**Long short-term memory.**
*Neural Computation*, 9(8), 1735–1780.
https://doi.org/10.1162/neco.1997.9.8.1735

**[18]** Cho, K., Van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014).
**Learning phrase representations using RNN encoder-decoder for statistical machine translation.**
*EMNLP 2014.*
https://arxiv.org/abs/1409.0473

**[19]** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., & Polosukhin, I. (2017).
**Attention is all you need.**
*NeurIPS 2017*, 30, 5998–6008.
https://arxiv.org/abs/1706.03762

**[20]** Schuster, M., & Paliwal, K. K. (1997).
**Bidirectional recurrent neural networks.**
*IEEE Transactions on Signal Processing*, 45(11), 2673–2681.
https://doi.org/10.1109/78.650093

**[21]** Hannun, A. Y., Rajpurkar, P., Haghpanahi, M., Tison, G. H., Bourn, C., Turakhia, M. P., & Ng, A. Y. (2019).
**Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network.**
*Nature Medicine*, 25(1), 65–69.
https://doi.org/10.1038/s41591-018-0268-3

**[22]** Ismail Fawaz, H., Forestier, G., Weber, J., Idoumghar, L., & Muller, P. A. (2019).
**Deep learning for time series classification: A review.**
*Data Mining and Knowledge Discovery*, 33(4), 917–963.
https://doi.org/10.1007/s10618-019-00619-1

**[23]** Wang, Z., Yan, W., & Oates, T. (2017).
**Time series classification from scratch with deep neural networks: A strong baseline.**
*2017 International Joint Conference on Neural Networks (IJCNN)*, 1578–1585.
https://doi.org/10.1109/IJCNN.2017.7966039

**[24]** Bai, S., Kolter, J. Z., & Koltun, V. (2018).
**An empirical evaluation of generic convolutional and recurrent networks for sequence modeling.**
*arXiv preprint.*
https://arxiv.org/abs/1803.01271

---

## SECTION 4: PPG Signal Morphology & the Multi-Dynamic Index (MDI)
> Papers on PPG waveform analysis, morphological indices, and physiological markers

**[25]** Allen, J. (2007).
**Photoplethysmography and its application in clinical physiological measurement.**
*Physiological Measurement*, 28(3), R1–R39.
https://doi.org/10.1088/0967-3334/28/3/R01

**[26]** Millasseau, S. C., Ritter, J. M., Takazawa, K., & Chowienczyk, P. J. (2003).
**Contour analysis of the photoplethysmographic pulse measured at the finger.**
*Journal of Hypertension*, 21(8), 1468–1472.
https://doi.org/10.1097/00004872-200308000-00010

**[27]** Elgendi, M. (2012).
**On the analysis of fingertip photoplethysmogram signals.**
*Current Cardiology Reviews*, 8(1), 14–25.
https://doi.org/10.2174/157340312801215782

**[28]** Takazawa, K., Tanaka, N., Fujita, M., Matsuoka, O., Saiki, T., Aikawa, M., & Ibukiyama, C. (1998).
**Assessment of vasoactive agents and vascular aging by the second derivative of photoplethysmogram waveform.**
*Hypertension*, 32(2), 365–370.
https://doi.org/10.1161/01.HYP.32.2.365

**[29]** Giannakakis, G., Grigoriadis, D., Giannakaki, K., Simantiraki, O., Roniotis, A., & Tsiknakis, M. (2019).
**Review on psychological stress detection using biosignals.**
*IEEE Transactions on Affective Computing*, 13(1), 440–460.
https://doi.org/10.1109/TAFFC.2019.2927337

**[30]** Charlton, P. H., Bonnici, T., Tarassenko, L., Clifton, D. A., Beale, R., & Watkinson, P. J. (2016).
**An assessment of algorithms to estimate respiratory rate from the electrocardiogram and photoplethysmogram.**
*Physiological Measurement*, 37(4), 610–626.
https://doi.org/10.1088/0967-3334/37/4/610

**[31]** Elgendi, M., Norton, I., Brearley, M., Abbott, D., & Schuurmans, D. (2013).
**Systolic peak detection in acceleration photoplethysmograms measured from emergency responders in tropical conditions.**
*PLOS ONE*, 8(10), e76585.
https://doi.org/10.1371/journal.pone.0076585

**[32]** Liang, Y., Elgendi, M., Chen, Z., & Ward, R. (2018).
**An optimal filter for short photoplethysmogram signals.**
*Scientific Data*, 5(1), 180076.
https://doi.org/10.1038/sdata.2018.76

---

## SECTION 5: Stress Detection from Wearable Physiological Signals
> Papers on stress classification using PPG, EDA, ECG, and multi-modal signals

**[33]** Sriramprakash, S., Prasanna, V. D., & Murthy, O. R. (2017).
**Stress detection in working people.**
*Procedia Computer Science*, 115, 359–366.
https://doi.org/10.1016/j.procs.2017.09.090

**[34]** Siirtola, P. (2019).
**Continuous stress detection using the sensors of commercial smartwatch.**
*Proceedings of the 2019 ACM International Joint Conference on Pervasive and Ubiquitous Computing*, 1198–1201.
https://doi.org/10.1145/3341162.3344831

**[35]** Gedam, S., & Paul, S. (2021).
**A review on mental stress detection using wearable sensors and machine learning techniques.**
*IEEE Access*, 9, 84045–84066.
https://doi.org/10.1109/ACCESS.2021.3085502

**[36]** Delmastro, F., Di Martino, F., & Dolciotti, C. (2020).
**Cognitive training and stress detection in MCI frail older people with wearable sensors and machine learning.**
*IEEE Access*, 8, 38219–38230.
https://doi.org/10.1109/ACCESS.2020.2975758

**[37]** Sano, A., & Picard, R. W. (2013).
**Stress recognition using wearable sensors and mobile phones.**
*2013 Humaine Association Conference on Affective Computing and Intelligent Interaction*, 671–676.
https://doi.org/10.1109/ACII.2013.117

**[38]** Koldijk, S., Sappelli, M., Verberne, S., Neerincx, M. A., & Kraaij, W. (2014).
**The SWELL knowledge work dataset for stress and user modeling research.**
*Proceedings of the 16th International Conference on Multimodal Interaction*, 291–298.
https://doi.org/10.1145/2663204.2663257

---

## SECTION 6: Transfer Learning and Domain Adaptation for Physiological Signals

**[39]** Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014).
**How transferable are features in deep neural networks?**
*NeurIPS 2014*, 27, 3320–3328.
https://arxiv.org/abs/1411.1792

**[40]** Pan, S. J., & Yang, Q. (2010).
**A survey on transfer learning.**
*IEEE Transactions on Knowledge and Data Engineering*, 22(10), 1345–1359.
https://doi.org/10.1109/TKDE.2009.191

**[41]** Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021).
**Deep learning for ECG analysis: Benchmarks and insights from PTB-XL.**
*IEEE Journal of Biomedical and Health Informatics*, 25(5), 1519–1528.
https://doi.org/10.1109/JBHI.2020.3022989

**[42]** Mehari, T., & Strodthoff, N. (2022).
**Self-supervised representation learning from 12-lead ECG data.**
*Computers in Biology and Medicine*, 141, 105114.
https://doi.org/10.1016/j.compbiomed.2021.105114

---

## SECTION 7: Signal Preprocessing, Filtering, and Feature Engineering

**[43]** Clifford, G. D., Azuaje, F., & McSharry, P. E. (Eds.). (2006).
**Advanced methods and tools for ECG data analysis.**
*Artech House.* ISBN: 978-1580539326

**[44]** Selesnick, I. W., & Burrus, C. S. (1998).
**Generalized digital Butterworth filter design.**
*IEEE Transactions on Signal Processing*, 46(6), 1688–1694.
https://doi.org/10.1109/78.678493

**[45]** Orphanidou, C., Bonnici, T., Charlton, P., Clifton, D., Vallance, D., & Tarassenko, L. (2015).
**Signal-quality indices for the electrocardiogram and photoplethysmogram: Derivation and applications to wireless monitoring.**
*IEEE Journal of Biomedical and Health Informatics*, 19(3), 832–838.
https://doi.org/10.1109/JBHI.2014.2338351

**[46]** Krishnan, R., Natarajan, B., & Warren, S. (2010).
**Two-stage approach for detection and reduction of motion artifacts in photoplethysmographic data.**
*IEEE Transactions on Biomedical Engineering*, 57(8), 1867–1876.
https://doi.org/10.1109/TBME.2009.2039568

**[47]** Elgendi, M., Fletcher, R., Liang, Y., Howard, N., Lovell, N. H., Abbott, D., & Ward, R. (2019).
**The use of photoplethysmography for assessing hypertension.**
*npj Digital Medicine*, 2(1), 60.
https://doi.org/10.1038/s41746-019-0136-7

---

## SECTION 8: Classical Machine Learning for Biosignal Classification

**[48]** Cortes, C., & Vapnik, V. (1995).
**Support-vector networks.**
*Machine Learning*, 20(3), 273–297.
https://doi.org/10.1007/BF00994018

**[49]** Breiman, L. (2001).
**Random forests.**
*Machine Learning*, 45(1), 5–32.
https://doi.org/10.1023/A:1010933404324

**[50]** Cover, T., & Hart, P. (1967).
**Nearest neighbor pattern classification.**
*IEEE Transactions on Information Theory*, 13(1), 21–27.
https://doi.org/10.1109/TIT.1967.1053964

**[51]** Domingos, P., & Pazzani, M. (1997).
**On the optimality of the simple Bayesian classifier under zero-one loss.**
*Machine Learning*, 29(2–3), 103–130.
https://doi.org/10.1023/A:1007413511361

**[52]** Quinlan, J. R. (1986).
**Induction of decision trees.**
*Machine Learning*, 1(1), 81–106.
https://doi.org/10.1007/BF00116251

---

## SECTION 9: Additional Highly Relevant Supporting References

**[53]** Shaffer, F., & Ginsberg, J. P. (2017).
**An overview of heart rate variability metrics and norms.**
*Frontiers in Public Health*, 5, 258.
https://doi.org/10.3389/fpubh.2017.00258

**[54]** Kaur, B., Singh, D., & Roy, P. P. (2021).
**A novel scheme for stress detection using a signal quality index and machine learning.**
*Biomedical Signal Processing and Control*, 69, 102861.
https://doi.org/10.1016/j.bspc.2021.102861

**[55]** Kingma, D. P., & Ba, J. (2015).
**Adam: A method for stochastic optimization.**
*International Conference on Learning Representations (ICLR 2015).*
https://arxiv.org/abs/1412.6980

---

## 📊 Reference Coverage Map

| Project Component | References Covered |
|---|---|
| WESAD Dataset | [1], [33], [36], [37] |
| PPG-DaLiA Dataset | [2], [29] |
| BIDMC / IEEE Dataset | [3], [45] |
| VitalDB Dataset | [4] |
| Self-Supervised Learning (SSL) | [6], [7], [8], [9], [10], [11], [12], [13], [14], [15] |
| Autoencoder Architecture | [8], [42] |
| ResNet1D Model | [16], [22], [23] |
| LSTM / GRU Models | [17], [18], [22] |
| Transformer Model | [19], [22] |
| BiLSTM Model | [20], [22] |
| CNN+LSTM Model | [22], [24] |
| PPG Morphology & MDI | [25], [26], [27], [28], [30], [31], [32] |
| Preprocessing Pipeline | [43], [44], [45], [46], [47] |
| Stress Detection | [29], [33], [34], [35], [36], [37], [38] |
| Transfer Learning | [39], [40], [41], [42] |
| SVM | [48] |
| Random Forest | [49] |
| KNN | [50] |
| Naive Bayes | [51] |
| Decision Tree | [52] |
| HRV / Physiological Context | [53], [54] |
| Adam Optimizer | [55] |

---
*Total: 55 References | All verifiable on IEEE Xplore, PubMed, ACM DL, ArXiv, or Nature*
*Generated for: PPG Digital Twin Vasculature — SSL + MDI Research Paper*
