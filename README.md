# Image Captioning with Dot-Product Attention

A deep learning project for generating natural-language captions for
images using visual features from VGG16 and a bidirectional LSTM-based
captioning network with dot-product attention.

## Overview

The project combines computer vision and sequence modeling to generate
captions for images. It uses:

-   Pre-trained VGG16 for image feature extraction
-   Caption cleaning and tokenization
-   Bidirectional LSTM layers for visual and textual sequence modeling
-   Dot-product attention with softmax weighting
-   A dense decoder for next-word prediction
-   Autoregressive caption generation
-   BLEU-1 and BLEU-2 for caption evaluation

The implementation is based on the Flickr8k dataset.

## Dataset

Flickr8k contains:

-   8,091 images
-   40,455 captions
-   5 captions per image

The notebook loads image files and their corresponding captions, then
maps each image to its five reference captions.

## Pipeline

``` text
Flickr8k Images
       |
       v
VGG16 Feature Extraction
       |
       v
4096-D Image Features
       |
       +----------------------+
       |                      |
       v                      v
Caption Cleaning        Image Features
       |
       v
Tokenization
       |
       v
Bidirectional LSTM
       |
       +------ Dot-Product Attention
       |              |
       |              v
       |       Attention Context
       |              |
       +--------------+
                      |
                      v
              Dense Decoder
                      |
                      v
             Next-Word Prediction
                      |
                      v
              Generated Caption
```

## Image Feature Extraction

A pre-trained VGG16 network is used as the visual feature extractor. The
final classification layer is removed, and the output of the preceding
layer is used as the image representation.

Images are resized to `224 × 224 × 3` and preprocessed using the VGG16
preprocessing function.

The extracted image representation is used as input to the captioning
model.

## Caption Preprocessing

Captions are processed by:

1.  Converting text to lowercase
2.  Removing non-alphabetic characters
3.  Removing short tokens
4.  Adding `startseq` and `endseq` markers
5.  Tokenizing captions into integer sequences
6.  Padding sequences to a fixed maximum length

The notebook reports:

-   Vocabulary size: 8,768
-   Maximum caption length: 34

## Model Architecture

### Visual branch

``` text
VGG16 features
     |
Dropout(0.5)
     |
Dense(256, ReLU)
     |
RepeatVector
     |
Bidirectional LSTM(256)
```

### Text branch

``` text
Caption tokens
     |
Embedding(256)
     |
Dropout(0.5)
     |
Bidirectional LSTM(256)
```

### Attention

The model uses dot-product attention.

Attention scores are calculated between the projected visual sequence
and textual sequence using:

``` python
attention = Dot(axes=[2, 2])([fe2_projected, se3])
```

The scores are normalized with softmax:

``` python
attention_scores = Activation("softmax")(attention)
```

The resulting weights are used to construct an attention context vector,
which is combined with the image representation before decoding.

## Decoder

The attended context is concatenated with the visual feature
representation and passed through:

``` text
Dense(256, ReLU)
        |
Dense(vocabulary_size, Softmax)
```

The output represents the probability distribution over the vocabulary
for the next word.

## Training

The notebook implements:

-   Batch data generation
-   Padded caption sequences
-   One-hot encoded target words
-   Adam optimizer
-   Categorical cross-entropy loss
-   Validation during training
-   50 training epochs
-   Batch size of 32

Training is performed using a generator that creates image-caption
sequence pairs.

## Caption Generation

During inference, generation starts with:

``` text
startseq
```

The model predicts one word at a time. Each predicted word is appended
to the current sequence and fed back into the model until `endseq` is
generated or the maximum caption length is reached.

## Evaluation

Caption quality is evaluated using:

-   BLEU-1
-   BLEU-2

The notebook contains code to compare generated captions against the
five reference captions associated with each test image.

No final performance claim is made here because model performance should
be reported only after independently reproducing the training and
evaluation run.

## Technologies Used

-   Python
-   TensorFlow / Keras
-   NumPy
-   Matplotlib
-   Pillow
-   NLTK
-   Jupyter Notebook
-   VGG16
-   LSTM / BiLSTM
-   Dot-Product Attention

## Key Concepts

-   Computer Vision
-   Image Feature Extraction
-   Sequence Modeling
-   Bidirectional LSTM
-   Attention Mechanism
-   Natural Language Generation
-   Tokenization
-   Transfer Learning
-   BLEU Evaluation

## Project Structure

``` text
.
├── main.ipynb
└── README.md
```

The generated model and serialized feature/tokenizer files are optional
artifacts and should be included only if they are available in the
project repository.

## Future Improvements

-   Replace VGG16 with a more modern CNN or vision encoder
-   Experiment with GRU or Transformer-based decoders
-   Add beam search instead of greedy next-word selection
-   Tune attention and decoder architecture
-   Compare multiple captioning architectures
-   Add stronger evaluation metrics such as BLEU-3, BLEU-4, METEOR,
    ROUGE-L, or CIDEr
-   Build a simple web interface for uploading an image and generating
    its caption

