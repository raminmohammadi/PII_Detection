import numpy as np
import json
import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, Dropout, TimeDistributed, Concatenate, concatenate
from tensorflow.keras.layers import Bidirectional, LSTM, GaussianNoise, Conv1D, GlobalMaxPooling1D, Dense, GlobalAveragePooling1D
from tensorflow.keras import Model
from tensorflow.keras.regularizers import l2, l1
from tensorflow.keras.initializers import RandomUniform


tunned_hyper_parameters_medical = {'embedding_units': 96,
                         'cnn_filer_size_2': 96,
                         'cnn_activation_2': 'tanh',
                         'cnn_stride_size_2': 2,
                         'cnn_filer_size_5': 64,
                         'cnn_activation_5': 'tanh',
                         'cnn_stride_size_5': 1,
                         'cnn_filer_size_7': 128,
                         'cnn_activation_7': 'tanh',
                         'cnn_stride_size_7': 3,
                         'LSTM_units_1': 64,
                         'LSTM_units_2': 128,
                         'Dense_units_1': 112,
                         'Dense_activation_1': 'relu',
                         'Dense_units_2': 48,
                         'learning_rate': 0.008496767471380333}

def get_model(char2Idx: dict,
              case2Idx: dict,
              n_tags: int,
              Slength: int = 256,
              Wlength: int = 24,
              char_embedding_dim: int = 78,
              conv_n_filters: int = 64,
              lstm_units: int = 64):
    
    convs = []
    
    # Casing Input
    casing_input = Input(shape=(Slength,), name='casing_input', dtype=tf.int32)
    caseEmbeddings = np.identity(len(case2Idx), dtype='float32')
    casing = Embedding(input_dim=caseEmbeddings.shape[0],
                       output_dim=caseEmbeddings.shape[1],
                       weights = [caseEmbeddings,],
                       trainable=True,
                       name='casing_embedding')(casing_input)
    embed_casing_noise = GaussianNoise(0.1)(casing)
    dropout_casing = Dropout(0.5)(embed_casing_noise)
    
    # Character Input
    character_input = Input(shape=(Slength, Wlength,),name='char_input', dtype=tf.int32)
    embed_char_out = TimeDistributed(
        Embedding(input_dim=len(char2Idx),
                  output_dim=char_embedding_dim,
                  embeddings_initializer=RandomUniform(minval=-0.5, maxval=0.5),
                  trainable=True),
        name='char_embedding')(character_input)
    
    embed_char_noise = GaussianNoise(0.1)(embed_char_out)
    dropout_chars = Dropout(0.5)(embed_char_noise)
    
    for fsz in [2, 5, 7]:
        l_conv = TimeDistributed(Conv1D(filters=conv_n_filters,
                                        kernel_size=fsz,
                                        activation='relu', 
                                        kernel_regularizer=l2(1e-3),
                                        strides=1))(dropout_chars)
        l_noise = GaussianNoise(0.1)(l_conv)
        l_pool = TimeDistributed(GlobalMaxPooling1D())(l_noise)
        convs.append(l_pool)

    l_merge = Concatenate(axis=-1)(convs)
    output = concatenate([dropout_casing, l_merge])
                  
    output = Bidirectional(LSTM(units=lstm_units,
                                return_sequences=True,
                                dropout=0.3,
                                recurrent_dropout=0.3))(output)
                  
    output = Bidirectional(LSTM(units=lstm_units,
                                return_sequences=True,
                                dropout=0.3,
                                recurrent_dropout=0.3))(output)
                  
    output = TimeDistributed(Dense(128, activation='relu'))(output)
    output = TimeDistributed(Dense(64, activation='relu'))(output)    
                  
    output = TimeDistributed(Dense(n_tags+1, activation='softmax'))(output)

    model = Model(inputs=[casing_input, character_input], outputs=[output])
    
    return model


tunned_hyper_parameters = json.load(open('Sept_31.json', 'r'))


def get_tunned_model(char2Idx: dict,
              case2Idx: dict,
              n_tags: int,
              Slength: int = 32,
              Wlength: int = 12):
    
    convs = []
    # Casing Input
    casing_input = Input(shape=(Slength,), name='casing_input', dtype=tf.int32)
    caseEmbeddings = np.identity(len(case2Idx), dtype='float32')
    casing = Embedding(input_dim=caseEmbeddings.shape[0],
                       output_dim=caseEmbeddings.shape[1],
                       weights = [caseEmbeddings,],
                       trainable=True,
                       name='casing_embedding')(casing_input)
    embed_casing_noise = GaussianNoise(0.1)(casing)
    dropout_casing = Dropout(0.3)(embed_casing_noise)
    
    # Character Input
    character_input = Input(shape=(Slength, Wlength,),name='char_input', dtype=tf.int32)
    embed_char_out = TimeDistributed(
        Embedding(input_dim=len(char2Idx),
                  output_dim=tunned_hyper_parameters['embedding_units'],
                  embeddings_initializer=RandomUniform(minval=-0.5, maxval=0.5),
                  trainable=True),
        name='char_embedding')(character_input)
    
    embed_char_noise = GaussianNoise(0.1)(embed_char_out)
    dropout_chars = Dropout(0.3)(embed_char_noise)
    
    for fsz in [2, 5, 7, 9]:
        l_conv = TimeDistributed(Conv1D(filters=tunned_hyper_parameters[f"cnn_filer_size_{fsz}"],
                                        kernel_size=fsz,
                                        activation=tunned_hyper_parameters[f"cnn_activation_{fsz}"], 
                                        kernel_regularizer=l2(1e-3),
                                        strides=tunned_hyper_parameters[f"cnn_stride_size_{fsz}"]))(dropout_chars)
        l_noise = GaussianNoise(0.1)(l_conv)
        l_pool = TimeDistributed(GlobalMaxPooling1D())(l_noise)
        convs.append(l_pool)

    l_merge = Concatenate(axis=-1)(convs)
    output = concatenate([dropout_casing, l_merge])
                  
    output = Bidirectional(LSTM(units=tunned_hyper_parameters["LSTM_units_1"],
                                return_sequences=True,
                                dropout=0.4,
                                activation = tunned_hyper_parameters["LSTM_activation_1"],
                                recurrent_dropout=0.3))(output)
                  
    output = Bidirectional(LSTM(units=tunned_hyper_parameters["LSTM_units_2"],
                                return_sequences=True,
                                dropout=0.4,
                                activation = tunned_hyper_parameters["LSTM_activation_2"],
                                recurrent_dropout=0.3))(output)

    output = Bidirectional(LSTM(units=tunned_hyper_parameters["LSTM_units_2"],
                                return_sequences=True,
                                dropout=0.4,
                                activation = tunned_hyper_parameters["LSTM_activation_2"],
                                recurrent_dropout=0.3))(output)
    
                  
    output = TimeDistributed(Dense(tunned_hyper_parameters['Dense_units_1'],
                                   activation=tunned_hyper_parameters["Dense_activation_1"]))(output)
                  
    # output = TimeDistributed(Dense(tunned_hyper_parameters['Dense_units_2'],
    #                                activation=tunned_hyper_parameters["Dense_activation_2"]))(output)  
                  
    output = TimeDistributed(Dense(n_tags, activation='softmax'))(output)

    model = Model(inputs=[casing_input, character_input], outputs=[output])
    
    return model


def get_tunned_model_larger(char2Idx: dict,
              case2Idx: dict,
              n_tags: int,
              Slength: int = 32,
              Wlength: int = 12):
    
    convs = []
    # Casing Input
    casing_input = Input(shape=(Slength,), name='casing_input', dtype=tf.int32)
    caseEmbeddings = np.identity(len(case2Idx), dtype='float32')
    casing = Embedding(input_dim=caseEmbeddings.shape[0],
                       output_dim=tunned_hyper_parameters['casing_embedding_units'],
                       embeddings_initializer='uniform',
                       trainable=True,
                       mask_zero = tunned_hyper_parameters['casing_embedding_mask_zero'],
                       name='casing_embedding')(casing_input)
    embed_casing_noise = GaussianNoise(tunned_hyper_parameters['casing_noise_units'])(casing)
    dropout_casing = Dropout(tunned_hyper_parameters['casing_dropout_units'])(embed_casing_noise)
    
    # Character Input
    character_input = Input(shape=(Slength, Wlength,),name='char_input', dtype=tf.int32)
    embed_char_out = TimeDistributed(
        Embedding(input_dim=len(char2Idx),
                  output_dim=54,
                  embeddings_initializer=RandomUniform(minval=-0.5, maxval=0.5),
                  trainable=True),
        name='char_embedding')(character_input)
    
    embed_char_noise = GaussianNoise(tunned_hyper_parameters['char_noise_units'])(embed_char_out)
    dropout_chars = Dropout(tunned_hyper_parameters['char_dropout_units'])(embed_char_noise)
    
    for fsz in [2, 5, 7, 9]:
        l_conv = TimeDistributed(Conv1D(filters=tunned_hyper_parameters[f'{fsz}_cnn_units'],
                                        kernel_size=fsz,
                                        activation=tunned_hyper_parameters[f"{fsz}_activation_function"], 
                                        kernel_regularizer=l1(tunned_hyper_parameters[f'{fsz}_kernel_regularizer']),
                                        activity_regularizer=l2(tunned_hyper_parameters[f'{fsz}_kernel_regularizer']),
                                        strides=tunned_hyper_parameters[f'{fsz}_strides']))(dropout_chars)
        l_noise = GaussianNoise(tunned_hyper_parameters[f"{fsz}_gaussian_noise"])(l_conv)
        if tunned_hyper_parameters[f"{fsz}_global_pooling"] == "max":
            l_pool = TimeDistributed(GlobalMaxPooling1D())(l_noise)
        else:
            l_pool = TimeDistributed(GlobalAveragePooling1D())(l_noise)
        convs.append(l_pool)

    l_merge = Concatenate(axis=-1)(convs)
    output = concatenate([dropout_casing, l_merge])
                  
    output = Bidirectional(LSTM(units=tunned_hyper_parameters["LSTM_1_units"],
                                return_sequences=True,
                                dropout=tunned_hyper_parameters["LSTM_1_dropout"],
                                activation = tunned_hyper_parameters["LSTM_1_activation_function"],
                                recurrent_dropout=tunned_hyper_parameters["LSTM_1_recurrent_dropout"]))(output)
                  
    # output = Bidirectional(LSTM(units=tunned_hyper_parameters["LSTM_2_units"],
    #                             return_sequences=True,
    #                             dropout=tunned_hyper_parameters["LSTM_2_dropout"],
    #                             activation = tunned_hyper_parameters["LSTM_2_activation_function"],
    #                             recurrent_dropout=tunned_hyper_parameters["LSTM_2_recurrent_dropout"]))(output)
    
                  
    output = TimeDistributed(Dense(tunned_hyper_parameters['Dense_1_units'],
                                   activation=tunned_hyper_parameters["Dense_1_activation_function"]))(output)
                  
    output = TimeDistributed(Dense(tunned_hyper_parameters['Dense_2_units'],
                                   activation=tunned_hyper_parameters["Dense_2_activation_function"]))(output)  
                  
    output = TimeDistributed(Dense(n_tags+1, activation='softmax'))(output)

    model = Model(inputs=[casing_input, character_input], outputs=[output])
    
    return model

