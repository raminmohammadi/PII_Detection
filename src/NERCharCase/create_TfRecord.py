import os, pprint
import tensorflow as tf
import tensorflow_datasets as tfds
from absl import logging
import tensorflow_io as tfio

tf.get_logger().propagate = False
tf.get_logger().setLevel("ERROR")
pp = pprint.PrettyPrinter()
logging.set_verbosity(logging.ERROR)

# Directory of the raw data files
_train_data_root = 'datasets_as_sentences_json/train'

_data_root = './data/PIIs/'

batchSize = 512

AUTOTUNE = tf.data.AUTOTUNE
Slength = 32

def text_feature(value):
    return tf.train.Feature(bytes_list = tf.train.BytesList(value = [value.numpy()]))

def entities_feature(value):
    # return tf.train.Feature(int64_list = tf.train.Int64List(value = tf.strings.to_number(tf.strings.split(value, ','), tf.int64).numpy()[0]))
    return tf.train.Feature(bytes_list = tf.train.BytesList(value = [value.numpy()]))

def serialize_example(text, entities):
    feature = {
                'text': text_feature(tf.io.serialize_tensor(text)),
                'entities': entities_feature(tf.io.serialize_tensor(entities))
              }

    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    return example_proto.SerializeToString()

def parse_json(json_file: tf.Tensor):
    """Reads data from a json file"""
    raw_data = tf.io.read_file(json_file)
    Specs = {"text": tf.TensorSpec(tf.TensorShape([]), tf.string, name="text"),
             "entities": tf.TensorSpec(tf.TensorShape([None,]), tf.string, name="entities")}
    json_data = tfio.experimental.serialization.decode_json(raw_data, specs=Specs)
    return json_data['text'], json_data['entities']

def tf_serialize_example(text, entities):
    tf_string = tf.py_function(
        serialize_example,
        (text, entities),  # Pass these args to the above function.
        tf.string)      # The return type is `tf.string`.
    return tf.reshape(tf_string, ()) # The result is a scalar.



if __name__ == '__main__':
    
    # raw train dataset object
    raw_train_ds = tf.data.Dataset.list_files(str(_train_data_root + '/*.json')).map(map_func = lambda file: parse_json(file),
                                     num_parallel_calls = AUTOTUNE).map(tf_serialize_example)
    
    
    writer = tf.data.experimental.TFRecordWriter(os.path.join(_data_root, 'train.tfrecord'))
    writer.write(raw_train_ds)
    
    
    
    







