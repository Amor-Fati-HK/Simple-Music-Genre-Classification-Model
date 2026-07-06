# Simple-Music-Genre-Classification-Model

A deep learning model that classifies song lyrics into three genres: Rock, Pop, and Hip-Hop. This project was built as an educational exercise based on MIT coursework to practice Natural Language Processing and neural network architectures.

## Tech Stack
- Python 3, TensorFlow / Keras, Pandas, NumPy

## Model Architecture
- Preprocessing: `TextVectorization` layer (10,000 tokens, bigrams, `multi_hot` encoding).
- Hidden Layer: Dense (8 units, ReLU) with Dropout (0.5).
- Output Layer: Dense (3 units, Softmax).

## Performance
- Test Accuracy: ~73%
- Loss: Categorical Crossentropy

## Inference Example
Input: Lyrics from AC/DC's "Thunderstruck"
Output: 70.66% Rock | 29.33% Pop | 0.02% Hip-Hop
