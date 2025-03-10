import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input, BatchNormalization, Dropout
from tensorflow.keras.models import load_model
from tensorflow.keras.regularizers import l2
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.compat.v1 import set_random_seed
import datetime
import pickle
from keras.utils import get_custom_objects
import keras
import cores.PlotFunctions as PL

'''
@keras.saving.register_keras_serializable()
def louppe_loss(y_true, y_pred):
    # reference: https://github.com/glouppe/notebooks/blob/master/Direct%20density%20ratio%20estimation%20with%20backpropagation.ipynb
    loss = (y_true * (tf.math.sqrt(tf.math.exp(y_pred))) + (1.0 - y_true) * (1.0 / tf.math.sqrt(tf.math.exp(y_pred))))
    return  loss
'''
class BkgReweighting:
    
    def __init__(self, df_train_target, df_train_origin, df_validation_target, df_validation_origin, outputname=None,
                 seeds=None, nseeds=None,
                 training_vars=[]):
        print("Initializing background reweighting")
        self.df_train_target = df_train_target.copy()
        self.df_train_origin = df_train_origin.copy()
        self.df_validation_target = df_validation_target.copy()
        self.df_validation_origin = df_validation_origin.copy()
        
        print("Shape df_train_target: ", self.df_train_target.shape[0])
        print("Shape df_train_origin: ", self.df_train_origin.shape[0])
        print("Shape df_validation_target: ", self.df_validation_target.shape[0])
        print("Shape df_validation_origin: ", self.df_validation_origin.shape[0])
        

        #### Dealing with output folder and/or getting cache.
        if outputname is None:
            outputname = "TMP_"+datetime.datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
            print("Using TMP folder to save output: ", outputname)

        self.outputdir = "../models/"+outputname
        if os.path.exists(self.outputdir):
            self.cache = True
            with open(os.path.join(self.outputdir, "seeds.txt"), 'r') as f:
                seeds = f.readlines()[0]
                seeds = [int(seed) for seed in seeds.split(',')]
                nseeds = None
            with open(os.path.join(self.outputdir, "training_variables.txt"), 'r') as f:
                training_vars = [var.strip() for var in f.readlines()]
            print("Using output path that already exists: getting cached values!",
                  "\n\tSeeds: ", seeds,
                  "\n\tTraining vars:", training_vars)
                
        else:
            self.cache = False
            os.mkdir(self.outputdir)
            os.mkdir(os.path.join(self.outputdir, "h5models"))
            os.mkdir(os.path.join(self.outputdir, "scalers"))
            
        #### Working out the seeds
        if seeds is None and nseeds is None:
            raise Exception("You have to manually set seeds as list, or pass a number in nseeds")
        if seeds is not None and nseeds is not None:
            raise Exception("You can not pass seeds and nseeds at the same time")
        if seeds is not None:
            if not type(seeds) == list:
                raise Exception("Please pass seeds as list")
            self.seeds = seeds
        else:
            self.seeds = list(np.random.randint(low=10000, high=99999, size=nseeds))
            print(f"Generating {nseeds} seeds: {self.seeds}")
        with open(os.path.join(self.outputdir, "seeds.txt"), "w") as f: 
            f.write(','.join(str(i) for i in self.seeds))
        
        #### Checking variables to train
        if not self.cache and len(training_vars) == 0:
            raise Exception("You didn't pass any training variables and are not using cached value")
        self.training_vars = training_vars
        with open(os.path.join(self.outputdir, "training_variables.txt"), 'w') as f:
            f.write('\n'.join(self.training_vars))



        #### Dictionaries
        self.models = {}
        self.scalers = {}
        self.histories = {}
        
    
    def set_seed(self, seed):
        np.random.seed(seed)
        set_random_seed(seed)
        
    def prepare_data(self, X_all, Y_all, W_all):
        scaler_fname = os.path.join(self.outputdir, "scalers", f"scaler_{self.seed}.pkl")
        if self.cache:
            with open(scaler_fname, 'rb') as pkl:
                self.scalers[self.seed] = pickle.load(pkl, encoding='bytes')
        else:       
            self.X_train, self.X_val, self.Y_train, self.Y_val, self.W_train, self.W_val = train_test_split(X_all, Y_all, W_all, train_size=self.train_val_split)
            '''
            self.X_train = np.concatenate((self.X_train,self.X_val))
            self.X_val = self.X_train

            self.Y_train = np.concatenate((self.Y_train,self.Y_val))
            self.Y_val = self.Y_train

            self.W_train = np.concatenate((self.W_train,self.W_val))
            self.W_val = self.W_train
            '''
            self.scalers[self.seed] = StandardScaler()
            self.X_train = self.scalers[self.seed].fit_transform(self.X_train)
            self.X_val = self.scalers[self.seed].transform(self.X_val)
            with open(scaler_fname, 'wb') as pkl:
                pickle.dump(self.scalers[self.seed], pkl)
            
    def louppe_loss(self, y_true, y_pred):
        # reference: https://github.com/glouppe/notebooks/blob/master/Direct%20density%20ratio%20estimation%20with%20backpropagation.ipynb
        return (y_true * (tf.math.sqrt(tf.math.exp(y_pred))) + (1.0 - y_true) * (1.0 / tf.math.sqrt(tf.math.exp(y_pred))))

    
    def create_model(self, nnode=10,nhid=2):
        # Initial learning rate
        initial_lr = 0.01
        # Total decay steps (e.g., total training steps)
        decay_steps = 100*50
        # Alpha defines the minimum learning rate as a fraction of initial_lr (default 0 means 0 LR at the end)
        alpha = 0.0  
        cosine_decay = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=initial_lr,
            decay_steps=decay_steps,
            alpha=alpha
        )   

        

        if self.cache:
            print("Loading model from", self.model_path)
            get_custom_objects().update({"louppe_loss": self.louppe_loss})
            model = load_model(f'{self.model_path}.keras')#, custom_objects={'louppe_loss': louppe_loss})
        else:
            size = self.X_train.shape[1]
            inputs = Input(shape=(size,))
            hidden = Dense(nnode, kernel_initializer=tf.keras.initializers.GlorotNormal())(inputs)
            hidden = BatchNormalization()(hidden)  # Batch Norm before activation
            hidden = tf.keras.layers.ReLU()(hidden)  # Separate ReLU activation
            for i in range(nhid):
                hidden = Dense(nnode, kernel_initializer=tf.keras.initializers.GlorotNormal(), kernel_regularizer=l2(0.001))(hidden)
                hidden = BatchNormalization()(hidden)  # Batch Norm before activation
                hidden = tf.keras.layers.ReLU()(hidden)  # Separate ReLU activation
            
            hidden = Dropout(0.2)(hidden)
            outputs = Dense(1, activation='linear')(hidden)
            model = Model(inputs, outputs)

            adam = tf.keras.optimizers.Adam(learning_rate=cosine_decay)#)
            model.compile(loss=self.louppe_loss, optimizer=adam)
            #model.summary()
        return model
    
    def train_model(self, patience=30, epochs=300):
        if self.cache:
            return
        print('class weight', {0:self.train_target_class_weight, 1:1})
        self.histories[self.seed] = self.models[self.seed].fit(self.X_train, self.Y_train, shuffle=True, verbose=1, 
                                                            sample_weight=self.W_train,
                                                            #class_weight = {0:self.train_target_class_weight, 1:1},
                                                            callbacks = [EarlyStopping(monitor='val_loss', patience=patience, verbose=True),
                                                                        ModelCheckpoint(self.model_path+'.keras', monitor='val_loss', verbose=True, save_best_only=True) ],
                                                            epochs=epochs,
                                                            validation_data=(self.X_val, self.Y_val, self.W_val),
                                                            batch_size=1024)
        
        print("Done training")
        PL.plot_loss(history=self.histories[self.seed].history,
                        title=f"Seed {self.seed}",
                        plotname=os.path.join(self.model_path, "loss.pdf"))
    
    def train_or_load_reweight(self, train_val_split=0.5, nnode=10, nhid=2):
        print("train_or_load")
        self.train_val_split = train_val_split
        
        X_class1 = self.df_train_target[self.training_vars]
        X_class2 = self.df_train_origin[self.training_vars]        
        W_class1 = self.df_train_target['mc_sf']
        W_class2 = self.df_train_origin['mc_sf']

        self.train_target_class_weight = np.sum(self.df_train_origin['mc_sf']) / np.sum(self.df_train_target['mc_sf'])#X_class2.shape[0] // X_class1.shape[0] / 10
        #self.train_target_class_weight = len(X_class2) / len(X_class1)
        print(np.sum(self.df_train_origin['mc_sf']), np.sum(self.df_train_target['mc_sf']))
        print("train_target_class_weight is: ",self.train_target_class_weight) 
        print("load 1")
        print(type(X_class1), type(X_class2))
        print(X_class1.dtypes)
        print(X_class2.dtypes)
        X_all = pd.concat([X_class1.astype('float32'), X_class2.astype('float32')], ignore_index=True).to_numpy()
        #X_all = pd.concat([X_class1, X_class2], ignore_index=True).values
        print("load 2")
        Y_all = np.concatenate([np.zeros(X_class1.shape[0]), np.ones(X_class2.shape[0])])
        print("load 3")
        W_all = np.concatenate([W_class1, W_class2])
        W_all = np.where(Y_all == 0, W_all * self.train_target_class_weight, W_all * 1)#self.sig_class_weight) 
        W_all = W_all.astype('float32')
        del X_class1, X_class2, W_class1, W_class2
        print("combined datasets") 
        for seed in self.seeds:
            self.seed = seed
            self.set_seed(self.seed)
            print("preparing dataset for seed ",seed)
            self.prepare_data(X_all, Y_all, W_all)
        
            self.model_path = os.path.join(self.outputdir, "h5models", f"seed_{seed}")
            if not os.path.exists(self.model_path):
                os.mkdir(self.model_path)
            print("creating model")
            self.models[self.seed] = self.create_model(nnode=nnode,nhid=nhid)
            print("training model")
            self.train_model()
            
    def apply_reweighting_dataframe(self, dataframe):
        print("apply_reweighting_dataframe") 
        if not self.models:
            raise Exception("You should first run method 'train_or_load_reweight'")
        
        if type(dataframe) == str:
            if not hasattr(self, dataframe):
                raise Exception(f"{dataframe} doesn't exist in Class.")
            dataframe = getattr(self, dataframe)
        
        yhats = {}
        X = dataframe[self.training_vars]
        for seed in self.seeds:
            scaledX = self.scalers[seed].transform(X.values)
            yhat = self.models[seed](scaledX)
            yhat = np.exp(yhat) / self.train_target_class_weight
            yhats[seed] = yhat
        
        print("yhat shape: ",yhat.shape)
        print("yhat man shape: ",np.median(list(yhats.values()), axis=0)[:,0].shape)
        print("dataframe shape: ",dataframe['mc_sf'].shape)
        dataframe['reweight_Smedian'] = np.median(list(yhats.values()), axis=0)[:,0] * dataframe['mc_sf'] 
        
