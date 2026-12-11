# How Regularization Affects Explanation Robustness: Implications for Trustworthy Neural Networks

Repository containing the code and the analysis for my bachelor's thesis project on explanation robustness and regularization

Main plots and comparisons can be found in ```regularization_analysis.ipynb``` and ```robustness_analysis.ipynb```

The ```cnn_analysis``` folder contains future works on images datasets such as ```MNIST```, and convolutional NN.

```utils/fuse_bn.py``` contains the implementation of the fusion of BN layers with an adjacent FC or Convolutional layer, necessary to compute LRP attribution for BN regularized networks.

The repository is forked from [here](https://doi.org/10.1007/978-3-032-08327-2_11).
The original paper can be found at this [link](https://doi.org/10.1007/978-3-032-08327-2_11).

A summary of the used pipeline is presented in the following:
![pipeline](https://github.com/ilariavascotto/XAI_robustness_analysis/blob/main/img/pipeline.png)

### Pipeline's Folders and File Description

The script ```neighbourhood_attr.py``` generates the neighbourhoods and the IG, DL and LRP attributions. These are then aggregated via ```aggregation.py``` and the robustness score is computed.
```tuning.ipynb``` should be used to tune the $k$-nn regressor and the choice of the threshold $r_{th}$. Chosen values presented in Appendix A are saved in ```parameters.joblib```.

The script ```new_net_training.py``` should be used when a new dataset (either already preprocessed or not) is added for testing and to train the three required nets. All datasets included in the paper are already saved in the ```dataset``` folder and the corresponding model weights are stored in ```models```.
The folders ```results_medoid``` and ```results_random``` contain the robustness scores, ensemble and individual attributions for each dataset-model pair, for both validation and test sets. 
The folder  ```results_roc_auc``` contains the data needed for ROC/AUC analysis, divided by aggregation method and neighbourhood generation. 

Example:
> python neighbourhood_attr.py --dataset adult --model_name model1 --type test --random --alpha 0.05 --alpha_cat 0.05 --k 5 --num 100

> python aggregation.py --dataset adult --model_name model1 --type test --agg ensemble --neigh medoid

Note that only some of the results are shared in this repository, due to size-limit requirements.
