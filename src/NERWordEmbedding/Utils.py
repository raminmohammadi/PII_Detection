from tensorflow import keras
import tensorflow as tf

class CustomNonPaddingTokenLoss(keras.losses.Loss):
    """
    CustomNonPaddingTokenLoss class defines a custom loss function for Named Entity Recognition (NER) models.

    Inherits from:
        keras.losses.Loss

    Methods:
        __init__: Initializes the CustomNonPaddingTokenLoss instance.
        call: Computes the loss value for NER predictions.
    """

    def __init__(self, name="custom_ner_loss"):
        """
        Initializes the CustomNonPaddingTokenLoss.

        Parameters:
            name (str): Name of the loss function (default is "custom_ner_loss").
        """
        super().__init__(name=name)

    def call(self, y_true, y_pred):
        """
        Computes the loss value for NER predictions.

        Parameters:
            y_true (tensor): True labels.
            y_pred (tensor): Predicted probabilities.

        Returns:
            tensor: Loss value.
        """
        loss = keras.losses.sparse_categorical_crossentropy(y_true, y_pred,
            from_logits=False, ignore_class=0,
        )
        # mask = tf.cast((y_true > 0), dtype=tf.float32)
        # loss = loss * mask
        return tf.reduce_sum(loss) / tf.reduce_sum(mask)


def masked_loss(y_true, y_pred):
    # Calculate the loss for each item in the batch.
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=False, reduction='none')
    loss = loss_fn(y_true, y_pred)

    # Mask off the losses on padding.
    mask = tf.cast(y_true != 0, loss.dtype)
    loss *= mask

    # Return the total.
    return tf.reduce_sum(loss)/tf.reduce_sum(mask)

class CustomLearningRateScheduler(keras.callbacks.Callback):
    """Learning rate scheduler which sets the learning rate according to schedule.

    Arguments:
      schedule: a function that takes an epoch index
          (integer, indexed from 0) and current learning rate
          as inputs and returns a new learning rate as output (float).
    """

    def __init__(self, schedule):
        super(CustomLearningRateScheduler, self).__init__()
        self.schedule = schedule
    
    def on_epoch_begin(self, epoch, logs=None):
        if not hasattr(self.model.optimizer, "lr"):
            raise ValueError('Optimizer must have a "lr" attribute.')
        # Get the current learning rate from model's optimizer.
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        # Call schedule function to get the scheduled learning rate.
        scheduled_lr = self.schedule(epoch, lr)
        # Set the value back to the optimizer before this epoch starts
        tf.keras.backend.set_value(self.model.optimizer.lr, scheduled_lr)
        print("\nEpoch %05d: Learning rate is %6.4f." % (epoch, scheduled_lr))
    
    
    
class CategoricalAccuracyWithoutPadding(tf.keras.metrics.Metric):
    """
    Computes categorical accuracy for non-padding tokens in a sequence.

    Inherits from:
        tf.keras.metrics.Metric

    Methods:
        __init__: Initializes the metric instance.
        update_state: Updates the state of the metric with new observations.
        result: Computes the result of the metric.
        reset_states: Resets the state of the metric.
    """

    def __init__(self, name='categorical_accuracy_without_padding', **kwargs):
        """
        Initializes the CategoricalAccuracyWithoutPadding metric.

        Parameters:
            name (str): Name of the metric (default is 'categorical_accuracy_without_padding').
            **kwargs: Additional keyword arguments.
        """
        super(CategoricalAccuracyWithoutPadding, self).__init__(name=name, **kwargs)
        self.correct_count = self.add_weight(name='correct_count', initializer='zeros')
        self.total_count = self.add_weight(name='total_count', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        """
        Updates the state of the metric with new observations.

        Parameters:
            y_true (tensor): True labels.
            y_pred (tensor): Predicted probabilities.
            sample_weight: (Optional) Sample weights.
        """
        padding_value = 0

        y_pred = tf.argmax(y_pred, axis=-1)
        # y_pred = tf.expand_dims(y_pred, axis=2)
        mask = tf.math.not_equal(y_true, padding_value)

        # Explicitly specify the dimensions of the mask
        mask_shape = tf.shape(y_true)
        mask = tf.reshape(mask, [mask_shape[0], mask_shape[1], mask_shape[2]])

        y_true_filtered = tf.boolean_mask(y_true, mask)
        y_pred_filtered = tf.boolean_mask(y_pred, mask)

        y_true_filtered = tf.cast(y_true_filtered, dtype=tf.int32)
        y_pred_filtered = tf.cast(y_pred_filtered, dtype=tf.int32)

        correct = tf.cast(tf.math.equal(y_true_filtered, y_pred_filtered), dtype=tf.float32)
        self.correct_count.assign_add(tf.reduce_sum(correct))
        self.total_count.assign_add(tf.cast(tf.size(correct), dtype=tf.float32))

    def result(self):
        """
        Computes the result of the metric.

        Returns:
            float: Categorical accuracy.
        """
        return self.correct_count / self.total_count

    def reset_state(self):
        """Resets the state of the metric."""
        self.correct_count.assign(0)
        self.total_count.assign(0)

    def get_config(self):
        """Returns the configuration of the metric."""
        config = super().get_config()
        config.update({
            'name': self.name,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Instantiates the metric from its configuration."""
        return cls(**config)