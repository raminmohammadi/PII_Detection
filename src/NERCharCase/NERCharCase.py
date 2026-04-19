import os, glob, ast, sys, pickle, json
sys.path.append('../Data/')

import numpy as np
import pandas as pd
from HFDatasetFormatter_assets import UNIFIED_ENCODING_SMALL, UNIFIED_ENCODING_MEDICAL, UNIFIED_ENCODING_MEDICAL_IOB_SHORT, mapping_index
from keras import backend as K

import tensorflow as tf
import tensorflow_text as text
from tqdm import tqdm

from dataclasses import dataclass
from LearningRateDecay import *
from NERCharCase_DataGen import DataGen
from NERCharCase_Model import *
from tensorflow.keras.callbacks import *
from tensorflow.data.experimental import AutoShardPolicy
from datetime import datetime
import logging, warnings
import mlflow

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

tf.config.experimental.enable_tensor_float_32_execution(False)
for gpu in tf.config.experimental.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
    


LR_SCHEDULE = {'char_casing':[# (epoch to start, learning rate) tuples
                    (10, 0.01),
                    (20, 0.001),
                    (30, 0.0001),
                    (60, 0.00001)]}

def lr_schedule(epoch, lr):
    """Helper function to retrieve the scheduled learning rate based on epoch."""
    if epoch < LR_SCHEDULE[0][0] or epoch > LR_SCHEDULE[-1][0]:
        return lr
    for i in range(len(LR_SCHEDULE)):
        if epoch == LR_SCHEDULE[i][0]:
            return LR_SCHEDULE[i][1]
    return lr

if __name__ == '__main__':
    
    train_path = str(sys.argv[1])
    dev_path = str(sys.argv[2])
    train_batch_size = int(sys.argv[3])
    dev_batch_size = int(train_batch_size/2)
    _Slength = int(sys.argv[4])
    _Wlength = int(sys.argv[5])
    char_embedding_dim = int(sys.argv[6])
    run_number = int(sys.argv[7])
    tuuned_model = sys.argv[8].capitalize() == 'True'
    patience = 30

    # tunned_hyper_parameters = json.load(open('Feb_15.json', 'r'))
    tunned_hyper_parameters = json.load(open('Sept_31.json', 'r'))

    
    ## Setup log directory
    current_directory = os.getcwd()
    log_directory = os.path.join(current_directory, r'logs')
    if not os.path.exists(log_directory):
        os.makedirs(log_directory)

    ## Setup logger
    logger = logging.getLogger(__name__)

    if not logger.handlers:
        file_hand_fd = logging.FileHandler(os.path.join(log_directory,'CharCaseNER_Model.log'))
        custom_format = logging.Formatter('%(asctime)s : %(name)s : %(levelname)s : %(message)s')
        file_hand_fd.setFormatter(custom_format)
        logger.addHandler(file_hand_fd)
        logger.setLevel(logging.DEBUG)
        
        
    data_Gen = DataGen(train_data_path = train_path,
                       dev_data_path = dev_path,
                       batchSize = train_batch_size,
                       batchSizeDev = dev_batch_size,
                       Slength = _Slength,
                       Wlength = _Wlength)
    
    strategy = tf.distribute.MultiWorkerMirroredStrategy()
    

    def categorical_accuracy_without_padding(y_true, y_pred):
        padding_value = 0
        # Create a mask to filter out padding values
        y_pred = tf.argmax(y_pred, axis=-1)
        y_pred = tf.expand_dims(y_pred, axis=2)
        mask = tf.math.not_equal(y_true, padding_value)
    
        # Extract non-padding values
        y_true_filtered = tf.boolean_mask(y_true, mask)
        y_pred_filtered = tf.boolean_mask(y_pred, mask)
    
        # Cast both tensors to int32 for comparison
        y_true_filtered = tf.cast(y_true_filtered, dtype=tf.int32)
        y_pred_filtered = tf.cast(y_pred_filtered, dtype=tf.int32)
    
        # Calculate accuracy by comparing non-padding values
        correct = tf.cast(tf.math.equal(y_true_filtered, y_pred_filtered), dtype=tf.int32)                      
        accuracy = K.sum(correct) / len(correct)
     
        return accuracy

    with strategy.scope():
        LR_SCHEDULE = LR_SCHEDULE['char_casing']

        if tuuned_model:
            model = get_tunned_model(char2Idx = data_Gen.char_embedder.char2Idx,
                                  case2Idx = data_Gen.case_embedder.case2Idx,
                                  n_tags = len(set(UNIFIED_ENCODING_MEDICAL_IOB_SHORT.values())),
                                  Slength = _Slength,
                                  Wlength = _Wlength)
            model.compile(optimizer=tf.keras.optimizers.Adam(0.0002), 
            # model.compile(optimizer=tf.keras.optimizers.Adam(tunned_hyper_parameters['learning_rate']), 
                          loss='sparse_categorical_crossentropy',
                          metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name = 'sparse_categorical_accuracy'),
                                  categorical_accuracy_without_padding])
            model.load_weights('models/2024-04-09 12:24:02.960803_Model_50_Calibrated_run_number_/weights/CharCaseNER_model_weights.modelcp-047-0.2397-0.9191')
        else:
            model = get_model(char2Idx = data_Gen.char_embedder.char2Idx,
                          case2Idx = data_Gen.case_embedder.case2Idx,
                          n_tags = len(set(UNIFIED_ENCODING_MEDICAL_IOB_SHORT.values())),
                          Slength = _Slength,
                          Wlength = _Wlength,
                          char_embedding_dim = char_embedding_dim)

            model.compile(optimizer='adam', 
                          loss='sparse_categorical_crossentropy',
                          metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name = 'sparse_categorical_accuracy'),
                                  categorical_accuracy_without_padding])
    
    # mlflow.tensorflow.autolog(every_n_iter=2)
    
    folderName = os.path.join("models", str(datetime.now()) + "_Model_{}_Calibrated_run_number_".format(run_number)) 
    
    os.makedirs(folderName)
    os.mkdir(folderName + "/weights")
    
    
    model_details = {'trainBatchSize': train_batch_size,
                     'devBatchSize': dev_batch_size,
                     '_Slength': _Slength,
                     '_Wlength': _Wlength,
                     'char_embedding_dim': char_embedding_dim,
                     'run_number': run_number}
    
    with open(folderName + "/model_details.json", "w") as f:
        json.dump(model_details, f)


    def myprint(s):
        with open(os.path.join(folderName,'modelsummary.txt'),'a') as f:
            print(s, file=f)

    model.summary(print_fn=myprint)    
        
    fPath = folderName + "/" 
    fName = 'CharCaseNER_model_weights.model' + \
    'cp-{epoch:03d}-{val_loss:.4f}-{val_sparse_categorical_accuracy:.4f}'
    
    weights_path = fPath + "weights/" + fName 
    bfName = folderName + "/" + 'CharCaseNER_model_tf.pb'
    
    
    valLossCheckPointCallBack = tf.keras.callbacks.ModelCheckpoint(weights_path,
                                                                   monitor='val_loss',
                                                                   save_freq='epoch',
                                                                   save_weights_only=False,
                                                                   save_best_only=True,
                                                                   verbose=1,
                                                                   mode='min')

    valAccCheckPointCallBack = tf.keras.callbacks.ModelCheckpoint(weights_path,
                                                                   monitor='val_categorical_accuracy_without_padding',
                                                                   save_freq='epoch',
                                                                   save_weights_only=False,
                                                                   save_best_only=True,
                                                                   verbose=1,
                                                                   mode='max')
    
    valEralyStoppingCallBackLoss = tf.keras.callbacks.EarlyStopping(monitor='val_loss', 
                                                                    verbose=1,
                                                                    patience=patience,
                                                                    mode='min',
                                                                    restore_best_weights=True)

    valAEralyStoppingCallBackACC = tf.keras.callbacks.EarlyStopping(monitor='val_categorical_accuracy_without_padding', 
                                                                    verbose=1,
                                                                    patience=patience,
                                                                    mode='max',
                                                                    restore_best_weights=True)

    
    tensorboard = tf.keras.callbacks.TensorBoard(log_dir=fPath + './logs',
                                                 histogram_freq = 1,
                                                 profile_batch = '500,520')

    learningRateDecay = CustomLearningRateScheduler(lr_schedule)


    callBacks = [valAEralyStoppingCallBackACC,
                 valAccCheckPointCallBack,
                 valLossCheckPointCallBack,
                 valEralyStoppingCallBackLoss,
                 # learningRateDecay,
                 tensorboard]
    
    
    model_info = model.fit(data_Gen.train_ds.repeat(),
                           validation_data = data_Gen.dev_ds.repeat(),
                           steps_per_epoch = 12,
                           validation_steps = 12,
                           epochs = 400,
                           use_multiprocessing = True,
                           callbacks=callBacks, verbose = True, shuffle=True)
    
    
    model.save(fPath + 'Entire_model/')
    
    # mlflow.end_run()
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.experimental_new_converter=True
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS,
                                           tf.lite.OpsSet.SELECT_TF_OPS,
                                           tf.float16]
    tfmodel = converter.convert()
    open(fPath + "tflite_model_1.tflite", "wb").write(tfmodel)
    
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
    # converter.inference_input_type = tf.float32  # or tf.uint8
    tflite_quant_model = converter.convert()
    open(fPath + "tflite_model_2.tflite", "wb").write(tflite_quant_model)