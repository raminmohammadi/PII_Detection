import tensorflow as tf
from tf.keras import layers
import numpy as np

ID2MEDICALTAG = {0:'[PAD]', 1:'OTHER', 2:'NAME', 3:'ADDRESS', 
            4: 'SSN', 5:'DATE', 6:'AGE', 7:'PHONE', 8:'EMAIL',
            9:'ID', 10:'ORG', 11:'PLATE_NUMBER', 
            12: 'PROFESSION', 13:'GENDER', 14:'DOCTOR', 15: 'PATIENT',
            16: 'MRN', 17: 'DOB', 18: 'URL', 19:'CREDIT_CARD', 20:'RACE'}



class TransformerBlock(layers.Layer):
    """
    TransformerBlock class implements a single block of the Transformer architecture.

    Parameters:
        embed_dim (int): The dimensionality of the embedding.
        num_heads (int): Number of attention heads.
        ff_dim (int): Dimensionality of the feedforward neural network layer.
        rate (float): Dropout rate.

    Attributes:
        att (tf.keras.layers.MultiHeadAttention): Multi-head self-attention layer.
        ffn (tf.keras.Sequential): Feedforward neural network layer.
        layernorm1 (tf.keras.layers.LayerNormalization): Layer normalization after the self-attention.
        layernorm2 (tf.keras.layers.LayerNormalization): Layer normalization after the feedforward neural network layer.
        dropout1 (tf.keras.layers.Dropout): Dropout layer after the self-attention.
        dropout2 (tf.keras.layers.Dropout): Dropout layer after the feedforward neural network layer.
    """

    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        """
        Initializes the TransformerBlock.

        Parameters:
            embed_dim (int): The dimensionality of the embedding.
            num_heads (int): Number of attention heads.
            ff_dim (int): Dimensionality of the feedforward neural network layer.
            rate (float): Dropout rate.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        self.att = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim
        )
        self.ffn = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(ff_dim, activation="relu"),
                tf.keras.layers.Dense(embed_dim),
            ]
        )
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(rate)
        self.dropout2 = tf.keras.layers.Dropout(rate)

    def call(self, inputs, training=False):
        """
        Defines the forward pass for the TransformerBlock.

        Parameters:
            inputs (tensor): Input tensor.
            training (bool): Whether the model is in training mode or not.

        Returns:
            tensor: Output tensor.
        """
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "rate": self.rate,
        })
        return config

class TokenAndPositionEmbedding(layers.Layer):
    """
    TokenAndPositionEmbedding class combines token embeddings and positional embeddings.

    Parameters:
        maxlen (int): Maximum sequence length.
        vocab_size (int): Size of the vocabulary.
        embed_dim (int): Dimensionality of the embeddings.

    Attributes:
        token_emb (tf.keras.layers.Embedding): Token embedding layer.
        pos_emb (tf.keras.layers.Embedding): Positional embedding layer.
    """

    def __init__(self, maxlen, **kwargs):
        """
        Initializes the TokenAndPositionEmbedding.

        Parameters:
            maxlen (int): Maximum sequence length.
            vocab_size (int): Size of the vocabulary.
            embed_dim (int): Dimensionality of the embeddings.
        """
        super().__init__()
                # Initialize the Transformer layer with the specified encoder type
        self.embeddings = np.load('albert_embedding_weights.npy')
        old_vocab_size, embedding_dim = self.embeddings.shape

        self.token_emb = tf.keras.layers.Embedding(
            input_dim=embedding_dim.shape[0],
            output_dim=embedding_dim.shape[1],
            trainable=True  # Ensure the embedding layer is trainable
        )
        
        self.embedding_layer.build((None,))
        self.embedding_layer.set_weights([self.embeddings])

        self.maxlen = maxlen
        self.vocab_size = old_vocab_size
        self.embed_dim = embedding_dim.shape[1]
        self.pos_emb = tf.keras.layers.Embedding(input_dim=maxlen, output_dim=self.embed_dim)
        

    def call(self, inputs):
        """
        Defines the forward pass for the TokenAndPositionEmbedding.
    
        Parameters:
            inputs (tensor): Input tensor representing token indices.
    
        Returns:
            tensor: Combined token and positional embeddings.
        """
        maxlen = tf.shape(inputs)[-1]
        positions = tf.range(start=0, limit=maxlen, delta=1)
        position_embeddings = self.pos_emb(positions)
        token_embeddings = self.token_emb(inputs)
        return token_embeddings + position_embeddings


    def get_config(self):
        config = super().get_config()
        config.update({
            "maxlen": self.maxlen,
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
        })
        return config


def create_ner_model(input_shape, num_tags,
                     maxlen=128,
                     num_heads=2,
                     ff_dim=32):
    """
    Creates a Named Entity Recognition (NER) model based on the Transformer architecture.

    Parameters:
        input_shape (tuple): Shape of the input data.
        num_tags (int): Number of unique tags for NER.
        vocab_size (int): Size of the vocabulary.
        maxlen (int): Maximum sequence length (default is 128).
        embed_dim (int): Dimensionality of the embeddings (default is 32).
        num_heads (int): Number of attention heads (default is 2).
        ff_dim (int): Dimensionality of the feedforward layer (default is 32).

    Returns:
        tf.tf.keras.Model: NER model.
    """
    inputs = tf.tf.keras.layers.Input(shape=input_shape)
    x = TokenAndPositionEmbedding(maxlen)(inputs)
    x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
    x = tf.tf.keras.layers.Dropout(0.1)(x)
    x = tf.tf.keras.layers.Dense(ff_dim, activation="relu")(x)
    x = tf.tf.keras.layers.Dropout(0.1)(x)
    # new
    x = tf.tf.keras.layers.Dense(ff_dim / 2, activation="relu")(x)
    x = tf.tf.keras.layers.Dropout(0.1)(x)
    # until here
    outputs = tf.tf.keras.layers.Dense(num_tags, activation="softmax")(x)
    model = tf.tf.keras.Model(inputs=inputs, outputs=outputs)
    return model














