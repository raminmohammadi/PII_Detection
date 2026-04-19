import os, glob, ast, sys, pickle, json
from Transformer_NER import create_ner_model
from Utils import CustomNonPaddingTokenLoss, CustomLearningRateScheduler, CategoricalAccuracyWithoutPadding
import numpy as np
from dataclasses import dataclass
import tensorflow as tf
from tensorflow import keras  
import tensorflow_text as text
import logging, warnings
from Transformer_Data_Generator import TransformerDataGen, ID2MEDICALTAG, en_vocab
from tags import *
from tensorflow.keras.callbacks import *
from tensorflow.data.experimental import AutoShardPolicy
from datetime import datetime


logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

LR_SCHEDULE = [(10, 0.002),
               (30, 0.001),
               (50, 0.0008),
               (80, 0.0006),
               (100, 0.0001),
               (120, 0.00001)]
               

def lr_schedule(epoch, lr):
    """Helper function to retrieve the scheduled learning rate based on epoch."""
    if epoch < LR_SCHEDULE[0][0] or epoch > LR_SCHEDULE[-1][0]:
        return lr
    for i in range(len(LR_SCHEDULE)):
        if epoch == LR_SCHEDULE[i][0]:
            return LR_SCHEDULE[i][1]
    return lr    
    
    
if __name__ == '__main__':
    
    train_path = sys.argv[1]
    dev_path = sys.argv[2]
    _Slength = int(sys.argv[3])
    train_batch_size = int(sys.argv[4])
    dev_batch_size = int(train_batch_size/2)
    # encoder_number_of_layers = int(sys.argv[5])
    embedding_dim = int(sys.argv[5])
    number_of_attention_heads = int(sys.argv[6])
    fully_connected_dim = int(sys.argv[7])
    run_number = sys.argv[8]
    patience = int(sys.argv[9])
    word_level = sys.argv[10].lower() == 'true'
        
    ## Setup log directory
    current_directory = os.getcwd()
    log_directory = os.path.join(current_directory, r'logs')
    if not os.path.exists(log_directory):
        os.makedirs(log_directory)

    ## Setup logger
    logger = logging.getLogger(__name__)


    if not logger.handlers:
        file_hand_fd = logging.FileHandler(os.path.join(log_directory,
                                                        'Transformer_NER_Model.log'))
        custom_format = logging.Formatter('%(asctime)s : %(name)s : %(levelname)s : %(message)s')
        file_hand_fd.setFormatter(custom_format)
        logger.addHandler(file_hand_fd)
        logger.setLevel(logging.DEBUG)


    # if word_level:
    #     data_Gen = TransformerDataGenWordLevel(train_data_path = train_path,
    #                               dev_data_path = dev_path,
    #                               batchSize = train_batch_size,
    #                               batchSizeDev = dev_batch_size,
    #                               Slength = _Slength)

    # else:
    data_Gen = TransformerDataGen(train_data_path = train_path,
                                  dev_data_path = dev_path,
                                  batchSize = train_batch_size,
                                  batchSizeDev = dev_batch_size,
                                  Slength = _Slength)
    
    strategy = tf.distribute.MultiWorkerMirroredStrategy()
    en_vocab = list(set(en_vocab))
    input_shapes = (train_batch_size, _Slength)  # Adjust batch_size and max_length according to your data
    num_tags = len(set(UNIFIED_ENCODING_MEDICAL_IOB.values()))
    vocab_size = len(en_vocab)
 

    with strategy.scope():
        loss = CustomNonPaddingTokenLoss()
        sparse_accuracy = CategoricalAccuracyWithoutPadding()
        model = create_ner_model(input_shape = input_shapes, 
                                     num_tags = num_tags,
                                     vocab_size = vocab_size,
                                     embed_dim=embedding_dim,
                                     num_heads=number_of_attention_heads,
                                     ff_dim=fully_connected_dim)
        
        model.compile(optimizer=keras.optimizers.Adam(0.005), 
                      loss=keras.losses.sparse_categorical_crossentropy, 
                      metrics=[keras.metrics.SparseCategoricalAccuracy(name='sparse_categorical_accuracy'),
                               sparse_accuracy])
       
    folderName = os.path.join("models",
                              str(datetime.now()) + "_Model_{}_Calibrated_run_number_".format(run_number)) 
    os.makedirs(folderName)
    os.mkdir(folderName + "/weights")
    
    
    model_details = {'embedding_dim': embedding_dim,
                    'input_shape': str(input_shapes),
                    'number_of_attention_heads': number_of_attention_heads,
                    'fully_connected_dim': fully_connected_dim,
                    'maximum_position_encoding': embedding_dim,
                    'run_number': run_number,
                    'devBatchSize': dev_batch_size,
                    'trainBatchSize': train_batch_size,
                    '_Slength': _Slength}
    
    with open(folderName + "/model_details.json", "w") as f:
        json.dump(model_details, f)

    fPath = folderName + "/" 
    fName = 'classification_model_weights.model' + \
    'cp-{epoch:03d}-{val_loss:.3f}-{val_categorical_accuracy_without_padding:.3f}'
    
    weights_path = fPath + "weights/" + fName 
    bfName = folderName + "/" + 'classification_model_tf.pb'
    
    valLossCheckPointCallBack = tf.keras.callbacks.ModelCheckpoint(weights_path,
                                                                   monitor='val_loss',
                                                                   save_freq='epoch',
                                                                   save_weights_only=False,
                                                                   save_best_only=True,
                                                                   verbose=1,
                                                                   mode='min')
    
    valAccuracyCheckPointCallBack = tf.keras.callbacks.ModelCheckpoint(weights_path,
                                                                   monitor='val_categorical_accuracy_without_padding',
                                                                   save_freq='epoch',
                                                                   save_weights_only=False,
                                                                   save_best_only=True,
                                                                   verbose=1,
                                                                   mode='max')
    
    valEralyStoppingCallBackPRC = tf.keras.callbacks.EarlyStopping(monitor='val_categorical_accuracy_without_padding', 
                                                                verbose=1,
                                                                patience=patience,
                                                                mode='max',
                                                                restore_best_weights=True)
    
    valEralyStoppingCallBackLoss = tf.keras.callbacks.EarlyStopping(monitor='val_loss', 
                                                                verbose=1,
                                                                patience=patience,
                                                                mode='min',
                                                                restore_best_weights=True)
    
    learningRateDecay = CustomLearningRateScheduler(lr_schedule)
    
        
    tensorboard = tf.keras.callbacks.TensorBoard(log_dir=fPath + './logs',
                                                     histogram_freq = 1,
                                                     profile_batch = '500,520')
    
    callBacks = [valLossCheckPointCallBack, valEralyStoppingCallBackPRC,
                 tensorboard, valAccuracyCheckPointCallBack,
                valEralyStoppingCallBackLoss]
    if word_level:
        # model_info = model.fit(data_Gen.train_datagen(),
        #                    validation_data = data_Gen.dev_datagen(),
        #                    steps_per_epoch = 8,
        #                    validation_steps = 4,
        #                    epochs = 100,
        #                    use_multiprocessing = True,
        #                    callbacks=callBacks, verbose = 1)
        model.fit(data_Gen.train_datagen(),
                  validation_data = data_Gen.dev_datagen(),
                  batch_size=10, callbacks=callBacks, verbose = 1)
    else:    
        model_info = model.fit(data_Gen.train_ds.repeat(),
                           validation_data = data_Gen.dev_ds.repeat(),
                           steps_per_epoch = 8,
                           validation_steps = 4,
                           epochs = 100,
                           use_multiprocessing = True,
                           callbacks=callBacks, verbose = 1)
    
    
    model.save(fPath + 'Entire_model/')
    model.save(fPath + 'model.keras')
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.experimental_new_converter=True
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS,
                                            tf.lite.OpsSet.SELECT_TF_OPS,
                                          tf.float16]
    tfmodel = converter.convert()
    open(fPath + "Transformer_model_FP16.tflite", "wb").write(tfmodel)
    
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.experimental_new_converter=True
    experimental_new_quantizer = True
    converter.allow_custom_ops = True
    converter.optimizations = [tf.lite.OpsSet.TFLITE_BUILTINS,
                              tf.lite.OpsSet.SELECT_TF_OPS,
                              tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float32]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS,
                                           tf.lite.OpsSet.SELECT_TF_OPS]

    converter._experimental_lower_tensor_list_ops = False
    tflite_quant_model = converter.convert()
    open(fPath + "Transformer_model_FP32.tflite", "wb").write(tflite_quant_model)


        