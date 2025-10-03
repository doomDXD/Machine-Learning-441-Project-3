import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix

def modelKfold(X, y, modelType, n_hiddenUnits, hiddenActive, outActive, kfolds, retrain, modelparams, metric, pipeline = None, do_print = False):
    kfold = KFold(kfolds, shuffle=True)
    models = []
    scores = []
    for trainindex, testindex in kfold.split(X, y):
        X_train = X[trainindex]
        y_train = y[trainindex]
        X_test = X[testindex]
        y_test = y[testindex]

        if pipeline != None:
            X_train = pipeline.fit_transform(X_train)
            X_test = pipeline.transform(X_test)

        best_model = None
        best_score = np.inf

        for _ in range(retrain):
            if modelType == 'SCG':
                model = Model_SCG()
            elif modelType == 'LeapFrog':
                model = Model_LeapFrog()
            else:
                model = Model_GradientDecent()
        
            model.add(Linear(X.shape[1], n_hiddenUnits))
            model.add(hiddenActive)
            model.add(Linear(n_hiddenUnits, y.shape[1]))
            if outActive != None:
                model.add(outActive)
    
            model.fit(X_train, y_train, modelparams[0], modelparams[1], modelparams[2], modelparams[3], modelparams[4], do_print)

            pred = model.predict(X_test)

            score = metric.forward(pred, y_test)
            if score < best_score and not np.isnan(score):
                best_model = model
                best_score = score

        models.append(best_model)
        scores.append(best_score)

        kfold_score = np.array(scores)
        kfold_sd = np.std(kfold_score)
        kfold_score = np.mean(scores)


    return kfold_score, kfold_sd

def listmul(a, b):
    #element wise multiplication for list with the same shape
    return [a*b for a, b in zip(a, b)]

def listadd(a, b):
    #element wise addition for list with the same shape
    return [a+b for a, b in zip(a, b)]

def listsub(a, b):
    #element wise subtraction for list with the same shape
    return [a-b for a, b in zip(a, b)]

def listflatten(a):
    return np.concatenate([np.reshape(x, -1) for x in a])

def listsize(a):
    return np.sum([np.size(x) for x in a])

class Model:
    '''
    This is the Model class. It assumes to call Layer objects from the list of 
    layers stored in "self.layers". Note that we have three main (visible) 
    methods:
    
    add = This method adds a Layer class instance to self.layers. 
    predict = This method computes the forward pass for the input data. 
    fit = This method trains the model by using the "backward" method of 
    each layer.
    
    Finally, there is also a hidden method: _fit_on_epoch. 
    This method performs one batch gradient descent update for a given batch of 
    data. We repeat this function "epochs" number of times in the "fit" method.
    '''
    def __init__(self):
        self.layers = []
        self.loss = []
        self.loss_valid = []
     
    def add(self, layer):
        self.layers.append(layer)
     
    def predict(self, X):
        '''
        This model predicts the data. 
        Note X must be of shape (batch_size, n_features)
        '''
        # Forward pass
        pred_ = X.copy()
        for i, _ in enumerate(self.layers):
            pred_ = self.layers[i].forward(pred_)
             
        return pred_
     
    def fit(self):
        raise NotImplementedError

class Layer:
    '''
    This is the Layer abstract class. All our layers will have this as 
    their parent class. Note we can already say that we will need a 
    "forward" and "backward" method for each layer, since data must be 
    passed forward and backward. 
    '''
    def __init__(self):
        self.trainable = True
 
    def __str__(self):
        raise NotImplementedError
    
    def forward(self, inputs):
        raise NotImplementedError
        
    def backward(self, grad):
        raise NotImplementedError
    
class Model_GradientDecent(Model):
    def fit(
        self, 
        X_train, 
        Y_train, 
        loss_fn,
        learning_rate,
        dummy_scale = None,
        epsilon = 10**-5,
        epochs = 500,
        do_print = True,
        X_valid = None,
        Y_valid = None
    ):
        '''
        This method trains a model. 
        Shape of X_train = (batch_size, n_features)
        Shape of Y_train = (batch_size, C), 
        where C = 1 for regression and binary classification and 
        C = n_classes for multi-class classification.
        '''

        for epoch in range(epochs):
            tot_loss = 0
            for x, y in zip(X_train, Y_train):
                x = x.reshape((1, -1))
                y = y.reshape((1, -1))
                
                loss, loss_val = self._fit_on_epoch(x, y, learning_rate, loss_fn, X_valid, Y_valid)
                tot_loss += loss
            self.loss.append(tot_loss)
            self.loss_valid.append(loss_val)
            
            idx = np.random.shuffle(np.linspace(0, X_train.shape[0] - 1, X_train.shape[0]))
            X_train = X_train[idx].reshape(X_train.shape)
            
            Y_train = Y_train[idx].reshape(Y_train.shape)
     
    def _fit_on_epoch(self, X, Y, learning_rate, loss_fn, X_valid, Y_valid):
        # Note this method will be hidden because it starts with one underscore. 
        # Forward pass

        error_val = 0

        if not isinstance(X_valid, type(None)):
            forward = X_valid.copy()
            for i, _ in enumerate(self.layers):
                forward = self.layers[i].forward(forward)
             
            error_val = loss_fn.forward(forward, Y_valid)

        forward = X.copy()
        for i, _ in enumerate(self.layers):
            forward = self.layers[i].forward(forward)

        error = loss_fn.forward(forward, Y)
        gradient = loss_fn.backward()

        for i, _ in reversed(list(enumerate(self.layers))):
            # If not a linear layer, pass the gradient on to previous layer.
            if self.layers[i].type != 'Linear': 
                gradient = self.layers[i].backward(gradient)
            # If linear, pass back gradient of data, W, and b; then update W and b. 
            else: 
                gradient,grad_weights,grad_bias, weight, bias = self.layers[i].backward(gradient)
                self.layers[i].update_weights(weight - learning_rate*grad_weights, bias - learning_rate*grad_bias)
        return error, error_val
    
class Model_LeapFrog(Model):
    def __init__(self):
        super().__init__()
        self.list_trainable = True
        self.trainable = []
        self.a = 0
        self.v = 0
        self.s = 0
        self.del_t = 0.5
        self.i = 0
        self.j = 2
        self.p = 1
        self.delta = 1
        self.delta_1 = 0.001
        self.m = 3
        self.t = -1
        self.list_trainable = True
        
        self.init = True

    def fit(
        self, 
        X_train, 
        Y_train, 
        loss_fn,
        dummy_lr = None,
        dummy_scale = None,
        epsilon = 10**-5,
        max_iters = 500,
        do_print = True,
        X_valid = None, 
        Y_valid = None
    ):
        
        if not isinstance(X_valid, type(None)):
            forward = X_valid.copy()
            for i, _ in enumerate(self.layers):
                forward = self.layers[i].forward(forward)
             
            error = loss_fn.forward(forward, Y_valid)
            self.loss_valid.append(error)

        forward = X_train.copy()
        for i, _ in enumerate(self.layers):
            forward = self.layers[i].forward(forward)
             
        error = loss_fn.forward(forward, Y_train)
        self.loss.append(error)

        gradient = loss_fn.backward()

        gradients = []
        weights = []
        biases = []

        for i, _ in reversed(list(enumerate(self.layers))):
            if self.layers[i].type != 'Linear':
                gradient = self.layers[i].backward(gradient)
            else:
                gradient, weight_grad, bias_grad, weight, bias = self.layers[i].backward(gradient)
                if self.list_trainable:
                    self.trainable.append(self.layers[i])
                gradients.append(weight_grad)
                gradients.append(bias_grad)
                weights.append(weight)
                weights.append(bias)
        self.list_trainable = False
        prev_weights = None

        if self.init:
            self.init = False
            new_a = self.a = [-x for x in gradients]
            new_v = self.v = [0.5*x*self.del_t for x in self.a]
        prev_v = self.v.copy()

        new_weights = None
        new_gradients = gradients

        while (np.linalg.norm(listflatten(self.a)) > epsilon and self.t <= max_iters):
            self.t += 1
            v_norm = np.linalg.norm(listflatten(self.v))
            w_norm = v_norm*self.del_t

            if w_norm < self.delta:
                self.p += self.delta_1
                self.del_t *= self.p
            else:
                self.v = [self.delta*x/(self.del_t*v_norm) for x in self.v]

            if self.s >= self.m:
                self.del_t = self.del_t/2
                self.s = 0
                weights = [(x + y)/2 for x, y in zip(weights, prev_weights)]
                self.v = [(x + y)/4 for x, y in zip(self.v, prev_v)]

            new_weights = [x + y*self.del_t for x, y in zip(weights, self.v)]

            do = True
            while (np.linalg.norm(listflatten(new_v)) <= np.linalg.norm(listflatten(self.v)) and self.t <= max_iters) or do:
                do = False
                for i, _ in enumerate(self.trainable):
                    self.trainable[i].update_weights(new_weights[i*2], new_weights[i*2+1])
    
                if not isinstance(X_valid, type(None)):
                    forward = X_valid.copy()
                    for i, _ in enumerate(self.layers):
                        forward = self.layers[i].forward(forward)
                    
                    self.loss_valid.append(loss_fn.forward(forward, Y_valid))
                
                forward = X_train.copy()
                for i, _ in enumerate(self.layers):
                    forward = self.layers[i].forward(forward)
                     
                self.loss.append(loss_fn.forward(forward, Y_train))
                gradient = loss_fn.backward()
        
                new_gradients = []
        
                for i, _ in reversed(list(enumerate(self.layers))):
                    if self.layers[i].type != 'Linear':
                        gradient = self.layers[i].backward(gradient)
                    else:
                        gradient, weight_grad, bias_grad, weight, bias = self.layers[i].backward(gradient)
        
                        new_gradients.append(weight_grad)
                        new_gradients.append(bias_grad)

                new_a = [-x for x in new_gradients]
                new_v = [x + y*self.del_t for x, y in zip(self.v, new_a)]
    
                if np.dot(listflatten(new_a), listflatten(self.a)) > 0:
                    self.s = 0
                else:
                    self.s += 1
                    self.p = 1
    
                if np.linalg.norm(listflatten(new_a)) > epsilon:
                    if np.linalg.norm(listflatten(new_v)) > np.linalg.norm(listflatten(self.v)):
                        self.i = 0
                    else:
                        prev_weights = weights.copy()
                        weights = new_weights.copy()
                        new_weights = [(x + y)/2 for x, y in zip(weights, prev_weights)]
                        self.i += 1
                        if self.i <= self.j:
                            new_v = [(x + y)/4 for x, y in zip(new_v, self.v)]
                        else:
                            new_v = [np.zeros(x.shape) for x in new_v]
                            self.j = 1
                            
                        self.t += 1

                        self.v = new_v.copy()
                        self.a = new_a.copy()
                    #End else
                #End if
                else:
                    break
            #End while
            self.v = new_v.copy()
            self.a = new_a.copy()
            prev_weights = weights.copy()
            weights = new_weights.copy()
        #End while
        if do_print:
            if self.t < max_iters:
                print(f"Terminated: finished in {self.t} iterations")
            else:
                print(f"failed to converge in {max_iters} iterations")

class Model_SCG(Model):
    '''
    This is the Model class. It assumes to call Layer objects from the list of 
    layers stored in "self.layers". Note that we have three main (visible) 
    methods:
    
    add = This method adds a Layer class instance to self.layers. 
    predict = This method computes the forward pass for the input data. 
    fit = This method trains the model by using the "backward" method of 
    each layer.
    
    Finally, there is also a hidden method: _fit_on_epoch. 
    This method performs one batch gradient descent update for a given batch of 
    data. We repeat this function "epochs" number of times in the "fit" method.
    '''
    def __init__(self):
        super().__init__()
        self.trainable = []

        self.list_trainable = True
        self.success = True
        self.lambda_bar = 0
        self.lambda_k = 0
        self.k = 1
        self.delta = 0
        self.p_norm = 0
        self.grad_loss = 0
        self.adj_loss = 0
        self.r_new = []
        self.p = []
        self.sigma_k = []
        self.s = []
        self.r = []
        self.init = True
        self.N = 0
     
    def fit(
        self, 
        X_train, 
        Y_train, 
        loss_fn,
        learning_rate = 10**-4, 
        scale = 10**-6,
        epsilon = 10**-5,
        max_iters = 500,
        do_print = True,
        X_valid = None,
        Y_valid = None
    ):
        '''
        This method trains a model. 
        Shape of X_train = (batch_size, n_features)
        Shape of Y_train = (batch_size, C), 
        where C = 1 for regression and binary classification and 
        C = n_classes for multi-class classification.
        '''

        self.lambda_k = scale
        gradients = []
        weights = []

        if not isinstance(X_valid, type(None)):
            forward = X_valid.copy()
            for i, _ in enumerate(self.layers):
                forward = self.layers[i].forward(forward)
                    
            self.loss_valid.append(loss_fn.forward(forward, Y_valid))
        
        forward = X_train.copy()
        for i, _ in enumerate(self.layers):
            forward = self.layers[i].forward(forward)
             
        error = loss_fn.forward(forward, Y_train)
        gradient = loss_fn.backward()
        self.loss.append(error)
        
        for i, _ in reversed(list(enumerate(self.layers))):
            if self.layers[i].type != 'Linear':
                gradient = self.layers[i].backward(gradient)
            else:
                gradient, weight_grad, bias_grad, weight, bias = self.layers[i].backward(gradient)
                if self.list_trainable:
                    self.trainable.append(self.layers[i])
                    
                gradients.append(weight_grad)
                gradients.append(bias_grad)
                weights.append(weight)
                weights.append(bias)

        self.p = self.r = [-x for x in gradients]
        self.N = listsize(weights)
        
        done = False
        while not done and self.k < max_iters:
            #Label A
            #Calculate second order information
            if self.success:
                self.p_norm = np.linalg.norm(listflatten(self.p))
                    
                self.sigma_k = learning_rate/self.p_norm

                new_weights = listadd(weights, [(self.sigma_k*x) for x in self.p])

                for i, _ in enumerate(self.trainable):
                    self.trainable[i].update_weights(new_weights[i*2], new_weights[i*2 + 1])
    
                forward = X_train.copy()
                for i, _ in enumerate(self.layers):
                    forward = self.layers[i].forward(forward)
    
                loss_fn.forward(forward, Y_train)
                gradient = loss_fn.backward()
    
                adj_grads = []
                for i, _ in reversed(list(enumerate(self.layers))):
                    if self.layers[i].type != 'Linear':
                        gradient = self.layers[i].backward(gradient)
                    else:
                        gradient, weight_grad, bias_grad, weight, bias = self.layers[i].backward(gradient)
                        adj_grads.append(weight_grad)
                        adj_grads.append(bias_grad)
                
                diff_temp = listsub(adj_grads, gradients)

                self.s = [x/self.sigma_k for x in diff_temp]
                self.delta = np.dot(listflatten(self.p), listflatten(self.s))
                #print("1")
    
            self.s = listadd(self.s, [(self.lambda_k-self.lambda_bar)*x for x in self.p])
            self.delta = self.delta + (self.lambda_k - self.lambda_bar)*self.p_norm**2
    
            #Make the hessian positive definite
            if self.delta <= 0:
                self.lambda_bar = 2*(self.lambda_k-2*(self.delta/self.p_norm**2))
                self.s = listadd(self.s, [(0.5*self.lambda_bar)*x for x in self.p])
                self.delta = -self.delta + self.lambda_k*(self.p_norm**2)
                self.lambda_k = self.lambda_bar
    
            #Calculate step size
            mu = np.dot(listflatten(self.p), listflatten(self.r))
            alpha = mu / self.delta
    
            #Calculate the comparison parameter
            new_weights = listadd(weights, [(alpha*x) for x in self.p])
            for i, _ in enumerate(self.trainable):
                    self.trainable[i].update_weights(new_weights[i*2], new_weights[i*2 + 1])
    
            if not isinstance(X_valid, type(None)):
                forward = X_valid.copy()
                for i, _ in enumerate(self.layers):
                    forward = self.layers[i].forward(forward)
                    
                loss_valid = loss_fn.forward(forward, Y_valid)

            #Calculate E(w(k) + alpha(k)p(k))
            forward = X_train.copy()
            for i, _ in enumerate(self.layers):
                forward = self.layers[i].forward(forward)
                 
            adj_error = loss_fn.forward(forward, Y_train)
            
            delt = 2*self.delta*(error - adj_error) / mu**2

            #Adjust weights
            if delt >= 0:
                weights = new_weights.copy()
                error = adj_error
                #self.loss.append(adj_error)
                
                gradient = loss_fn.backward()
    
                adj_grads = []
                for i, _ in reversed(list(enumerate(self.layers))):
                    if self.layers[i].type != 'Linear':
                        gradient = self.layers[i].backward(gradient)
                    else:
                        gradient, weight_grad, bias_grad, weight, bias = self.layers[i].backward(gradient)
                        adj_grads.append(weight_grad)
                        adj_grads.append(bias_grad)
                        
                r_new = [-x for x in adj_grads]

                self.lambda_bar = 0
                self.success = True

                #Restart algorithm
                if self.k % self.N == 0:
                    self.p = r_new.copy()
                    self.r = r_new.copy()
                    #self.delta = 0
                    #self.lambda_k = scale
                    #self.lambda_bar = 0
                    
                    #continue
                else:
                    #Create new conjugate direction
                    beta = (np.linalg.norm(listflatten(r_new))**2 - np.dot(listflatten(r_new), listflatten(self.r))) / mu
                    self.p = [y + beta*x for y, x in zip(r_new, self.p)]
    
                if delt >= 0.75:
                    #print("Hi")
                    #print(self.lambda_k)
                    self.lambda_k /= 2
                    #if self.lambda_k < scale:
                    #    self.lambda_k = scale
            else:
                self.lambda_bar = self.lambda_k
                self.success = False

            if delt < 0.25:
                #print("Hi")
                #self.lambda_k += self.delta*(1 - delt)/self.p_norm**2
                self.lambda_k *= 4
                if self.lambda_k > 10:
                    self.lambda_k = 10

            if np.linalg.norm(listflatten(self.r)) >= epsilon:
                self.k += 1
                self.loss.append(error)
                if not isinstance(X_valid, type(None)):
                    self.loss_valid.append(loss_valid)
                #weights = new_weights.copy()
                #error = adj_error
                #self.loss.append(error)
            else:
                done = True

        if do_print:  
            if self.k < max_iters:
                print(f"Terminated: finished in {self.k} iterations")
            else:
                print(f"failed to converge in {max_iters} iterations")

class Linear(Layer):
    '''
    This is the linear Layer class. 
    Note it is like the Dense layer in Keras without any activation function. 
    This layer returns Z = XW + B.
    '''
    def __init__(self, in_features, out_features):
        # Note we use super() since we need the self.trainable attribute of 
        # the abstract class Layer
        super().__init__()
        self.weights = np.random.uniform(-1/np.sqrt(in_features), 1/np.sqrt(in_features), (in_features, out_features))
        # Note, it is a row vector so that we broadcast along the rows
        self.bias = np.zeros((1, out_features)) 
        self.type = 'Linear'
    
    def __str__(self):
        return f'{self.type} Layer'
    
    def forward(self, inputs):
        # Forward propagation to get output of layer
        self.inputs = inputs
        return np.matmul(inputs, self.weights) + self.bias
    
    def backward(self, grad):
        # Given the upstream gradient = grad, compute downstream 
        # gradient = grad_inputs
        # Since this layer has trainable weights, also compute grad of 
        # W = grad_weights
        # and grad of b = grad_bias; then update these two trainable tensors. 

        grad_inputs = np.matmul(grad, self.weights.T)
        grad_weights = np.matmul(self.inputs.T, grad)
        grad_bias = np.sum(grad, axis=0, keepdims=True)
        return grad_inputs, grad_weights, grad_bias, self.weights, self.bias
    
    def update_weights(self, weights, bias):
        # Since we have trainable weights, 
        # update them with batch gradient descent.
        if self.trainable:
            self.weights = weights
            self.bias = bias

class ReLU(Layer):
    '''
    This is the Rectified Linear Unit (ReLU) activation function. 
    '''
    def __init__(self):
        self.type = 'ReLU'
 
    def __str__(self):
        return f'{self.type} Layer'
    
    def forward(self, inputs):
        self.inputs = inputs
        return np.maximum(0, inputs)
    
    def backward(self, grad):
        # Could do: grad*np.heaviside(self.inputs,0); but inefficient
        grad_inputs = grad * (self.inputs > 0)
        return grad_inputs

class Sigmoid(Layer):
    '''
    This is the Sigmoid activation function. 
    '''
    def __init__(self):
        self.type = 'Sigmoid'
 
    def __str__(self):
        return f'{self.type} Layer'
    
    def forward(self, inputs):
        self.outputs = 1 / (1 + np.exp(-inputs))
        return self.outputs
    
    def backward(self, grad):
        grad_inputs = grad * self.outputs * (1 - self.outputs)
        return grad_inputs
    
class MeanSquaredError(Layer):
    '''
    This is the Mean Squared Error Loss. Note we also treat it as a layer. 
    However, the forward and backward methods work slightly differently.
    The main difference is that the forward method receives the "inputs"
    which are the outputs of the neural network, and the "targets" 
    which are the actual values for the response variable. The backward
    method also does not have an upstream gradient.
    '''
    def __init__(self):
        pass
    
    def forward(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets
        return 0.5*np.mean((inputs - targets) ** 2)
    
    def backward(self):
        return (self.inputs - self.targets) / self.inputs.shape[0]

class SumSquaredError(Layer):
    '''
    This is the Mean Squared Error Loss. Note we also treat it as a layer. 
    However, the forward and backward methods work slightly differently.
    The main difference is that the forward method receives the "inputs"
    which are the outputs of the neural network, and the "targets" 
    which are the actual values for the response variable. The backward
    method also does not have an upstream gradient.
    '''
    def __init__(self):
        pass
    
    def forward(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets
        return 0.5*np.sum((inputs - targets) ** 2)
    
    def backward(self):
        return (self.inputs - self.targets)

class MeanAbsoluteError(Layer):
    '''
    This is the Mean Absolute Error Loss. Note we also treat it as a layer. 
    However, the forward and backward methods work slightly differently.
    '''
    def __init__(self):
        pass
    
    def forward(self, inputs, targets):
        self.inputs = inputs # Predictions
        self.targets = targets # Labels
        return np.mean(np.abs(inputs - targets))
    
    def backward(self):
        return np.sign(self.inputs - self.targets) / self.inputs.shape[0]

class BinaryCrossEntropy(Layer):
    '''
    This is the binary cross-entropy loss function.
    It assumes that both "inputs" and "targets" are column vectors. 
    '''
    def __init__(self):
        pass
    
    def forward(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets
        self.eps = 1e-8 # Added to avoid log(0)
        return -np.mean(targets*np.log(inputs+self.eps)+
                (1-targets)*np.log(1-inputs+self.eps))
    
    def backward(self):
        return (self.inputs-self.targets)/(self.inputs*(1-self.inputs)+
                                           self.eps)/self.inputs.shape[0]
    
class NegativeAccuracy(Layer):
    def __init__(self):
        pass

    def forward(self, inputs, targets):
        inputs = inputs.argmax(axis = 1)
        targets = targets.argmax(axis = 1)
        conf = confusion_matrix(targets, inputs)

        true = np.sum(np.diag(conf))
        return -true/np.sum(conf)


class SoftMax(Layer):
    '''
    This is the softmax activation function. 
    Note it is programmed to only be used with the 
    categorical cross-entropy loss. 
    '''
    def __init__(self):
        self.type = 'SoftMax'
 
    def __str__(self):
        return f'{self.type} Layer'
    
    def forward(self, inputs):
        exps = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.outputs = exps / np.sum(exps, axis=1, keepdims=True)
        return self.outputs
    
    def backward(self, grad):
        return grad

class CategoricalCrossEntropy(Layer):
    '''
    This is the categorical cross-entropy loss. 
    It is assumed that both "inputs" and "targets" are matrices of 
    shape (batch_size, n_classes).
    '''
    def __init__(self):
        pass
    
    def forward(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets
        self.eps = 1e-8

        return -np.mean(np.sum(targets * np.log(inputs + self.eps), axis=1))
    
    def backward(self):
        return (self.inputs - self.targets) / self.inputs.shape[0]