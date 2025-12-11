<div align="center">

<h1>[NeurIPS 2025] Generalizable Hand-Object Modeling from Monocular RGB Images via 3D Gaussians</h1>


<h4 align="center">
  <a href="https://neurips.cc/virtual/2025/loc/san-diego/poster/118719" target='_blank'>[Paper Page]</a> 

</h4>
<img src="assets/teaser.gif" width="90%">
</div>


## Setup with Conda

```bash
# create conda env
conda create -n dir python=3.9
# install torch
pip install torch==2.4.1+cu118 torchvision==0.19.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
# install other requirements
git clone --recursive https://github.com/ru1ven/HOGS.git
cd HOGS
pip install -r ./requirements.txt
```
## Dataset preparation
Download [Dexycb dataset](https://dex-ycb.github.io/) and [HO3D_v3 dataset](github.com/shreyashampali/ho3d?tab=readme-ov-file). Then use ```python preprocess_DexYCB.py``` or ```python preprocess_HO3D.py``` script to process them.

[Here](https://drive.google.com/drive/folders/1UdLqkYFQq3jI1Ng9SbXNN8PnVl8KPNxX?usp=sharing) is our pre-trained models and initially predicted hand-object pose jsons, using a monocular estimator, [HOISDF](https://github.com/amathislab/HOISDF). 


## Training
To train the model on DexYCB in two stages, first with initial training and then with pose refinement, run
```shell
python train_dexycb.py
python finetune_dexycb.py
```

To train the model on HO3D, run
```shell
python train_ho3d.py
```


## Acknowledgement
This project is built on source codes from [3DGS](https://github.com/graphdeco-inria/gaussian-splatting). 
We also use the data preprocessing script and part of the network implementations from [ARAH](https://github.com/taconite/arah-release).
We sincerely thank these authors for their awesome work.


## Mesh Extraction

For extracting explicit hand-object meshes, refer to [Gaussian Opacity Fields](https://github.com/autonomousvision/gaussian-opacity-fields). For geometric quality evaluation, we follow the scripts used in [gSDF](https://github.com/zerchen/gSDF) and [HOLD](https://github.com/zc-alexfan/hold). We will release ready-to-use mesh generation and validation scripts later.

<!-- ## Citation
If you find this work useful, please consider citing:
```

``` -->

## Acknowledgement
Some of the codes are built upon [3DGS](https://github.com/graphdeco-inria/gaussian-splatting), [3DGS-Avatar](https://github.com/mikeqzy/3dgs-avatar-release), [HOISDF](https://github.com/amathislab/HOISDF), [HOLD](https://github.com/zc-alexfan/hold), and [gSDF](https://github.com/zerchen/gSDF).
Thanks them for their great works!

