# MLP: Motion Label Prior for Temporal Sentence Localization in Untrimmed 3D Human Motions

## Description
Official PyTorch implementation of the paper [**"MLP: Motion Label Prior for Temporal Sentence Localization in Untrimmed 3D Human Motions"**](https://arxiv.org/abs/2404.13657)(TCSVT 2024).

![case_1](visuals/3503.jpg)
![case_2](visuals/h3d_687.jpg)

## Installation

<!-- <details><summary>Click to expand</summary> -->

### 1. Create conda environment

<!-- <details><summary>Instructions</summary> -->

```bash
conda create --name mlp python=3.12
conda activate mlp
```

Install [PyTorch 2.16](https://pytorch.org/) (CUDA 13.4 build) inside the conda environment, and install the following packages:

```bash
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu134
pip install transformers==5.27.1 peft==0.22.0 huggingface_hub==2.9.0
pip install numpy==2.5.5 scipy==1.18.1 h5py==3.16.0 einops==0.8.2
pip install hydra-core==1.3.8 omegaconf==2.3.1
pip install matplotlib==3.11.2 seaborn==0.13.2 tensorboard==2.22.0 tensorboardX==2.6.5
pip install tqdm coloredlogs orjson six pyyaml ipykernel
```

Check that the GPU is supported. For an H100 the list must contain ``sm_90``:

```bash
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
```

The environment was tested with Python 3.12 and PyTorch 2.16.0+cu134 on NVIDIA H100 NVL GPUs (driver 620.70). CUDA 13 builds need NVIDIA driver 580 or newer.

> :exclamation: The original environment (Python 3.7, PyTorch 1.13) does not support H100 GPUs. Its CUDA 11.7 build has no ``sm_90`` kernels, so PyTorch prints an incompatibility warning and the first matrix multiplication or GRU call spends several minutes compiling kernels.

</details>

#### Third-party files missing from this repository

``prepare/common/`` is imported by both training and data processing, and ``prepare/skeleton_example_h3d.npy`` by the feature extraction, but neither is included here. Copy them from [HumanML3D](https://github.com/EricGuo5513/HumanML3D) and [TMR](https://github.com/Mathux/TMR):

```bash
cp -r /path/to/HumanML3D/common prepare/common
cp /path/to/TMR/prepare/skeleton_example_h3d.npy prepare/
# np.float was removed from NumPy, and the import must also resolve from the project root
sed -i 's/np\.float\b/float/g; s/^from common\.quaternion/from .quaternion/' prepare/common/*.py
```

### 2. Download the datasets

<!-- <details><summary>Instructions</summary> -->

#### Motion representation

Thanks to [HumanML3D](https://github.com/EricGuo5513/HumanML3D), we adopt the same method to extract the joint information representation of both the BABEL/HumanML3D (Restore) dataset. Please follow the instructions of the ``raw_pose_processing.ipynb`` of the [HumanML3D](https://github.com/EricGuo5513/HumanML3D) repo, to get the ``pose_data`` folder. During this process, you need to download the corresponding [AMASS](https://amass.is.tue.mpg.de/) data set according to the prompts. It may take up to 2 days to complete the entire data processing.
After above, copy or symlink the pose_data folder in ``datasets/motions/``:
```bash
ln -s /path/to/HumanML3D/pose_data datasets/motions/pose_data
```

Then, we take scripts in [TMR](https://github.com/Mathux/TMR) to compute the HumanML3D Guo features on the whole AMASS (+HumanAct12) dataset. Run the following command:

```bash
python prepare/compute_guoh3dfeats.py
```

It should process the features (+ mirrored version) and saved them in ``datasets/motions/guoh3dfeats``. These features are common in TSLM because the annotation sources of BABEL and HumanML3D (Restore) datasets are from it.

#### Get motion-text annotations

##### BABEL dataset
> :exclamation: We cannot directly provide original data files to abide by the license.


Visit https://babel.is.tue.mpg.de/ to download BABEL dataset. At the time of experiment, we used ``babel_v1.0_release`` . BABEL dataset should be loacated at datasets/babel/babel_v1.0_release . File structures under ``datasets/babel/babel_v1.0_release`` looks like:
```
.
├── extra_train.json
├── extra_val.json
├── test.json
├── train.json
└── val.json
```

In order to follow the unified specification of AMASS annotations, we used [AMASS-Annotation-Unifier](https://github.com/Mathux/AMASS-Annotation-Unifier) to post-process these annotation data to obtain ``babel.json`` and ``babel_extra.json``. The entire pipeline is embedded in this project. Please run the following command:
```bash
python prepare/babel_aau.py
```

##### HumanML3D (Restore) dataset

We are very grateful to the original [HumanML3D](https://github.com/EricGuo5513/HumanML3D) for directly open-sourcing the annotation data. Here, we have provided the annotation data that conforms to the unified annotation specification of AMASS. Please see the file ``datasets/human3d/humanml3d.json`` for the new HumanML3D (Restore) dataset. This is the final valid version. As for the production process, please refer to the description in our paper.

Overall, the legal ``datasets`` folder structure is as follows:

```
datasets
├── babel
│   ├── babel_extra.json
│   ├── babel.json
│   └── splits
│       ├── test_extra.txt
│       ├── test.txt
│       ├── train_extra.txt
│       └── train.txt
├── humanml3d
│   ├── humanml3d.json
│   └── splits
│       ├── all.txt
│       ├── test.txt
│       ├── train.txt
│       └── val.txt
└── motions
│   ├── posedata
│   │   ├── ...
│   └── guoh3dfeats
│       ├── ...
```

<!-- </details> -->

### 3. Download text model dependencies

<!-- <details><summary>Instructions</summary> -->

#### Download Roberta and MPNet from __Hugging Face__
```bash
hf download FacebookAI/roberta-base --local-dir deps/roberta-base --include "*.json" --include "*.txt" --include "model.safetensors"
hf download sentence-transformers/all-mpnet-base-v2 --local-dir deps/all-mpnet-base-v2 --include "*.json" --include "*.txt" --include "model.safetensors"
```

The Roberta is used as a word embedding extractor, and MPNet calculates the similarity between texts and is used to measure false-negative moments.

<!-- </details> -->
<!-- </details> -->

## How to train MLP

<!-- <details><summary>Click to expand</summary> -->

The command to start MLP training is as follows:
```bash
# train MLP on BABEL dataset
python train.py model=mlp data=babel model.beta=0.1
# train MLP on HumanML3D (Restore) dataset
python train.py model=mlp data=humanml3d model.beta=0.2
```
You can modify the model parameters in the 'config/model/mlp.yaml' file. When running for the first time, the ``.h5`` file of the model input will be automatically generated, which may take 2-4 hours.

Similarly, to train MLPBase, please use the following command: 

```bash
# train MLPBase on BABEL dataset
python train.py model=mlpbase data=babel
# train MLPbase on HumanML3D (Restore) dataset
python train.py model=mlpbase data=humanml3d
```

<!-- </details> -->

## Grounding bimanual articulated hand-object interaction (ARCTIC)

MLPBase with hand-object motion as input: train on ARCTIC s01-s09 (s03 has no public motion), test on s10.

```bash
# features, annotations and splits -> datasets/arctic. Needs smplx, chumpy and trimesh (not in the mlp env)
python prepare/arctic_hoi.py --arctic_root /path/to/ARCTIC --mano_dir /path/to/mano_v1_2/models
# train, then evaluate (mlp env)
python train.py --config-name train_hoi
python eval.py folder=FOLDER
```

Input per frame, 360-frame windows at 30 fps, meters, origin = the object's position in frame 0 of the entire clip:

| Feature | Size | |
| --- | --- | --- |
| Hands | 126 + 126 | position and velocity (per second) of 2 x 21 joints |
| Global object motion | 9 + 9 | position and velocity of the base link's 3 surface keypoints |
| Links | 256 | for each link: BPS embedding + keypoint positions (9) and velocities (9) in the base link's frame -> shared MLP -> masked max pooling over links |

* Keypoints: farthest point sampling (K = 3) on each link's vertices, as in [arXiv 2608.03158](https://arxiv.org/abs/2608.03158).
* Windows always contain the whole queried segment: random in training, fixed per query in testing.
* ARCTIC repeats actions, so about 70% of the queries match several segments of their window. The main metrics are
  the ``_ckd`` ones, which accept any of them (they also pick ``model_best``); the others accept only the queried one.
  ``model.training_checked=true`` trains on all matching segments instead of the queried one.
* Another dataset needs a ``datasets/<name>`` folder in the same format (see ``prepare/arctic_hoi.py``; any number of
  links, link 0 = base).

hoi_gen as extra training data, still tested on ARCTIC s10:

```bash
python prepare/hoigen_hoi.py --hoigen_root /path/to/hoi_gen --motion_dir /path/to/hoi_gen_motion_data  # + yourdfpy
python train.py --config-name train_hoi 'data.sources.train=[arctic,hoi_gen]' \
    machine.num_epochs=30 model.optim.decay_step=15
```

* To pretrain on hoi_gen and fine-tune on ARCTIC: train with ``data.sources.train=[hoi_gen] machine.num_epochs=20
  model.optim.decay_step=10``, then on ARCTIC with ``init_from=FOLDER/checkpoints/latest/ckpt.pkl``.
* hoi_gen does not improve s10, whose objects are all in the training set. It does improve unseen objects (below).
* ``hoi_gen:train_1hinge`` instead of ``hoi_gen`` keeps the clips where one hinge moves. A source listed several times
  is drawn that many times as often.
* Verbs come from hoi_gen's phase notes (``prepare/hoigen_text.py``). ``datasets/hoi_gen/preprocess/segments.jsonl``
  has the note and the rule behind each one.
* Set the learning rate with ``model.optim.learning_rate``: ``machine.*`` does not reach the optimizer.

Unseen objects: three folds hold out one shape family each and test on all its clips. Pretrain for 10,000 steps on
``hoi_gen:pretrain_all``, or on ``hoi_gen:pretrain_unrelated``, which lacks the kinds of objects ARCTIC has, then
fine-tune on the fold:

```bash
python train.py --config-name train_hoi "data.sources.train=['hoi_gen:pretrain_all']" \
    "data.sources.test=['hoi_gen:val']" data.steps_per_epoch=1000 machine.num_epochs=10 model.optim.decay_step=5
# without init_from: ARCTIC only
python train.py --config-name train_hoi "data.sources.train=['arctic:train_foldA']" \
    "data.sources.test=['arctic:test_foldA']" init_from=FOLDER/checkpoints/latest/ckpt.pkl
```

Any-match R@1 (IoU 0.5) of the final checkpoint over the folds:

| | 100 epochs, mean of 3 seeds | 20 epochs (``machine.num_epochs=20 model.optim.decay_step=10``), 1 seed |
| --- | --- | --- |
| ARCTIC only | 48.7 | 47.9 |
| ARCTIC only, as many steps as with pretraining (its first stage is on the fold itself) | - | 49.1 |
| Pretrained on all | 51.0 | 53.7 |
| Pretrained without ARCTIC's kinds of objects | 51.8 | 52.1 |

Longer pretraining (30,000 or 60,000 steps) still improves on hoi_gen, but the gain on ARCTIC goes away.

Qualitative figure (ACM/SIGGRAPH column width): ground truth, ARCTIC only and pretrained on all hoi_gen, on examples of
the folds. Everything is written to ``outputs/qualitative``.

```bash
python qualitative/predict.py                       # mlp env. Runs: RUNS in the file
python qualitative/meshes.py                        # env with smplx, chumpy and trimesh
python qualitative/render.py                        # env with bpy 4.2. --shard i n splits the work over GPUs
python qualitative/figure.py                        # mlp env. figures/<id>.pdf and figures/overview.png
python qualitative/figure.py --ids A1250 C0335 B0453  # the chosen ones stacked: figures/comparison.pdf
```

* The examples are picked, not random: in ``candidates.json`` the pretrained model has IoU >= 0.6 and the ARCTIC-only
  one <= 0.3 for all three seeds. ``predict.py`` also prints how many queries go the other way (30, against 38).
* Another view of one example: ``render.py --ids C0192 --azimuth -25``. Any other query of ``predictions.json``:
  ``meshes.py --ids``, then ``render.py --ids``. Labels and colors: top of ``figure.py``; ``--iou`` shows the IoU of
  each prediction; ``--background dark``.
* For the template's font, put CTAN's ``fonts/libertine/opentype/LinLibertine_R{,I,B}.otf`` into
  ``outputs/qualitative/fonts``.

## Evaluating MLP

<!-- <details><summary>Click to expand</summary> -->

Use the following command to evaluate mlp:
```bash
python eval.py folder=FOLER
```

The ```FOLDER``` can be replaced with the main experiment, such as ```outputs/babel/batchsize64/mlp/2024-02-29_17-34-36```. After the evaluation, some visual results will be automatically generated in the 'FOLDER/qualitative' folder and top-5 'FOLDER/mlp/prediction' results in the prediction folder.

<!-- </details> -->


## Citation
If you find this code to be useful for your research, please consider citing.
```
@article{yan2024mlp,
  title={MLP: Motion Label Prior for Temporal Sentence Localization in Untrimmed 3D Human Motions},
  author={Yan, Sheng and Liu, Mengyuan and Wang, Yong and Liu, Yang and Liu, Hong},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  year={2024},
  publisher={IEEE}
}
```

## Acknowledgments

This code is standing on the shoulders of giants. We want to thank the following contributors that our code is based on:

[VSLNet](https://github.com/26hzhang/VSLNet), [LGI](https://github.com/JonghwanMun/LGI4temporalgrounding), [HumanML3D](https://github.com/EricGuo5513/HumanML3D)

## License

This code is distributed under an [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0)

