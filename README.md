# Learned Image Transcoding

Code based on [TIC](https://github.com/lumingzzz/TIC) and [CompressAI](https://github.com/InterDigitalInc/CompressAI), also JPEG-AI reference software.


## Install

```bash
git clone https://github.com/JoeK6279/Neural-transcoding-for-learned-and-traditional-image-codecs
cd Neural-transcoding-for-learned-and-traditional-image-codecs
pip install -U pip && pip install -e .
pip install timm tqdm click
pip install comet_ml 
```

## Pre-trained Weights
Download TIC and ScaleHyperprior pre-trained weights (MSE): [(link)](https://github.com/JoeK6279/Neural-transcoding-for-learned-and-traditional-image-codecs/releases/download/0.1/pretrained_weights.zip) 

For JPEG-AI, see below.

## Dataset
The following datasets are used and needed to be downloaded.
- Flicker2W (download [here](https://github.com/liujiaheng/CompressionData), and use [this script](https://github.com/xyq7/InvCompress/tree/main/codes/scripts) for preprocessing)
- Kodak  [(link)](https://r0k.us/graphics/kodak/)
- CLIC 2024 [(link)]()

## Example Usage
Update the configs (.yaml) in the `config` folder accordingly. (data path, comet setup etc.)

Currently, LIC supports `tic_hp, bmshj2018-hyperprior, cheng2020-attn`, add `_sfma` to each codec to enable SFMA modulation (either encoder or decoder side).

Run `python examples/transcode_adapter_v2_sfma.py` for both training and testing for regular transcoding.
-  `-T` for testing
-  `-Q` for specifying quality level
-  `-c` specifying config file


<!-- or run `bash run.sh` to replicate all the preliminary results. -->

### JPEG to LIC
Required to intall [jpegio](https://github.com/dwgoon/jpegio) library
```bash
git clone https://github.com/dwgoon/jpegio
cd jpegio
python setup.py install
``` 
Use `python examples/transcode_adapter_v2_jpeg.py`.


### JPEG-AI to LIC
We use JPEG-AI reference software for this part of experiment. The source code is inlcuded in this repo.

First, install necessary packages and download pre-trained weights following jpeg-ai-reference-software/README.

To run transcoding.
```bash
cd jpeg-ai-reference-software
python transcode_adapter_jpegAI_sfma.py [-Q] [-T] [-c]
```
The evaluation of YUV domain quality metric can be down in `jpeg-ai-qaf`, following the instruction in the README.