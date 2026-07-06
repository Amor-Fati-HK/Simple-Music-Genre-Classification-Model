# %%
import tensorflow as tf

# %%
from tensorflow import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %%
keras.utils.set_random_seed(42)

# %%
text_vectorization= keras.layers.TextVectorization(
    output_mode='multi_hot',
    standardize='lower_and_strip_punctuation',
    split='whitespace'
)

# %%
dataset=["I write, eras, rewrite",
         "Erase again, and then",
         "A poppy blooms.",
         "Hola! are you laid-back in Mexico"
        ]

# %%
text_vectorization.adapt(dataset)

# %%
vocabulary=text_vectorization.get_vocabulary()

# %%
len(vocabulary)

# %%
print('Vocabulary:')
print(vocabulary)

# %%
print(pd.DataFrame(vocabulary))

# %%
test_sentence="I write, rewrite, and still rewrite again"
encoded_sentence=text_vectorization(test_sentence)
print(encoded_sentence)

# %%
"stil" in vocabulary

# %%
text_vectorization("Sloan, HODL, DMD")

# %%
train_url = "https://www.dropbox.com/scl/fi/ito6bnl2yaf1uw0uqibzf/lyric_genre_train.csv?rlkey=04dkn5un2djza8x0bdmfnlw3u&st=y47qh8i4&dl=1"
val_url = "https://www.dropbox.com/scl/fi/xmywjzqsaa8n5sn1bs0t9/lyric_genre_val.csv?rlkey=hggbeo0s1iaxjpa6z80429xl9&st=6i7d8eau&dl=1"
test_url = "https://www.dropbox.com/scl/fi/fnocl69w9ojs9s5zb0xvf/lyric_genre_test.csv?rlkey=z4hjopw7vaihoh948cbb5mvdp&st=xwond7dp&dl=1"

train_df=pd.read_csv(train_url,index_col=0)
val_df=pd.read_csv(val_url,index_col=0)
test_df=pd.read_csv(test_url,index_col=0)

# %%
print(f"""
Train samples: {train_df.shape[0]}
Validation samples: {val_df.shape[0]}
Test samples: {test_df.shape[0]}
""")

# %%
train_df.head()

# %%
train_df.tail()

# %%
train_df['Genre'].value_counts()/ train_df.shape[0]

# %%
# Let's turn the target into a dummy vector

y_train = pd.get_dummies(train_df['Genre']).astype(int).to_numpy()
y_val   = pd.get_dummies(val_df['Genre']).astype(int).to_numpy()
y_test  = pd.get_dummies(test_df['Genre']).astype(int).to_numpy()

# %%
y_train

# %%
max_tokens=5000
text_vectorization=keras.layers.TextVectorization(
    max_tokens=max_tokens,
    output_mode="multi_hot")

# %%
text_vectorization.adapt(train_df['Lyric'])

# %%
text_vectorization.get_vocabulary()[:20]

# %%
text_vectorization.get_vocabulary()[-20:]

# %%
X_train = text_vectorization(train_df['Lyric'])
X_val = text_vectorization(val_df['Lyric'])
X_test = text_vectorization(test_df['Lyric'])

# %%
X_train

# %%
inputs=keras.Input(shape=(max_tokens, ))
x=keras.layers.Dense(8,activation="relu")(inputs)
outputs=keras.layers.Dense(3, activation="softmax")(x)

model=keras.Model(inputs,outputs)
model.summary()

# %%
model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# %%
history=model.fit(x=X_train, y=y_train,
                 validation_data=(X_val,y_val),
                 epochs=10,
                 batch_size=32)

# %%
model.evaluate(X_test, y_test)

# %%
#Adding Context with Bigrams

# %%
# Text Vectorization layer using bigrams
text_vectorization = keras.layers.TextVectorization(
    ngrams=2,
    output_mode="multi_hot")

# %%
text_vectorization.adapt(["the cat sat on the mat."])

# %%
text_vectorization.get_vocabulary()

# %%
# Text Vectorization layer using bigrams

text_vectorization = keras.layers.TextVectorization(
    ngrams=2,
    max_tokens=10000,  #note that we are increasing this from 5000 to accommodate bigrams
    output_mode="multi_hot",
)

# %%
# We run the STIE process on the training corpus
text_vectorization.adapt(train_df['Lyric'])

# %%
text_vectorization.get_vocabulary()[:10]

# %%
text_vectorization.get_vocabulary()[-10:]

# %%
X_train = text_vectorization(train_df['Lyric'])
X_val = text_vectorization(val_df['Lyric'])
X_test = text_vectorization(test_df['Lyric'])

# %%
inputs = keras.Input(shape=(10000,))
x = keras.layers.Dense(8, activation="relu")(inputs)
x = keras.layers.Dropout(0.5)(x)
outputs = keras.layers.Dense(3, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.summary()

# %%
model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# %%
# Fit model
model.fit(x=X_train, y=y_train,
          validation_data=(X_val, y_val),
          epochs=10,
          batch_size=32)

# %%
model.evaluate(x=X_test, y=y_test)

# %%
def lyric_predict(phrase):
    vect_data = text_vectorization([phrase])
    predictions = model.predict(vect_data)
    predictions
    print(f"{float(predictions[0,0] * 100):.2f} % Hip-Hop")
    print(f"{float(predictions[0,1] * 100):.2f} % Pop")
    print(f"{float(predictions[0,2] * 100):.2f} % Rock")

# %%
phrase = """
Thunder (ah-ah, ah-ah-ah)
Thunder (ah-ah, ah-ah-ah)
Thunder (ah-ah, ah-ah-ah)
Thunder (ah-ah, ah-ah-ah)
Thunder (ah-ah, ah-ah-ah)
Thunder (ah-ah, ah-ah-ah)
Thunder
Thunder
Thunder
Thunder
I was caught in the middle of a railroad track (thunder)
I look 'round and I knew there was no turning back (thunder)
My mind raced and I thought, "What could I do?" (Thunder)
And I knew there was no help, no help from you (thunder)
Sound of the drums beating in my heart
The thunder of guns, yeah
Tore me apart
You've been
Thunderstruck
Rode down the highway
Broke the limit, we hit the town
Went through to Texas, yeah, Texas, and we had some fun
We met some girls
Some dancers who gave a good time
Broke all the rules
Played all the fools
Yeah, yeah, they, they, they blew our minds
And I was shaking at the knees
Could I come again, please?
Yeah, them ladies were too kind
You've been
Thunderstruck
Thunderstruck
Yeah, yeah, yeah, thunderstruck
Ooh, thunderstruck
Yeah
I was shaking at the knees
Could I come again, please? Yeah
Thunderstruck
Thunderstruck
Yeah, yeah, yeah, thunderstruck
Thunderstruck
Yeah, yeah, yeah, said, yeah, it's alright
We're doin' fine
Yeah, it's alright
We're doin' fine, so fine
Thunderstruck
Yeah, yeah, yeah, thunderstruck
Thunderstruck
Thunderstruck (whoa, baby, baby)
Thunderstruck
You've been thunderstruck
Thunderstruck (ah-ah, ah-ah-ah)
Thunderstruck (ah-ah, ah-ah-ah)
Thunderstruck (ah-ah, ah-ah-ah)
You've been thunderstruck
"""

# %%
lyric_predict(phrase)

# %%


# %%



