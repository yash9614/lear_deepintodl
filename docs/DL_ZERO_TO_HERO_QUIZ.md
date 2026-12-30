# Deep Learning Zero-to-Hero Quiz Bank

127 practice questions from a Krish Naik-style Deep Learning fundamentals quiz.

Cover the answer, try out loud, then check.

Concepts are covered in the [cheat sheet](docs/DL_CONCEPTS_CHEATSHEET.md), [must-know list](docs/MUST_KNOW_CONCEPTS.md), and concept scripts.

---

## 1. How does deep learning mimic human ability?

- By taking coffee breaks
- By forgetting where it put its keys
- By recognizing patterns and making decisions
- By demanding weekends off

**Answer:** By recognizing patterns and making decisions  
Deep learning models learn hierarchical patterns from data (edges → shapes → objects, etc.) and use those representations to classify, predict, or generate outputs—similar in spirit to how humans recognize patterns and decide.

---

## 2. What is a key challenge in using neural networks for deep learning?

- They require a lot of snacks
- They need large amounts of data for effective training
- They demand high salaries
- They only work on Tuesdays

**Answer:** They need large amounts of data for effective training  
Neural nets have many parameters. Without enough diverse examples they overfit or fail to generalize. Data volume (and compute) is a core practical constraint.

---

## 3. Deep learning is primarily used over statistical machine learning when:

- You want to impress someone at a party
- The data is too small to be useful
- Features are complex and data volume is high
- The features are simple and structured

**Answer:** Features are complex and data volume is high  
Statistical / classical ML often works well with smaller data and hand-crafted or simple structured features. Deep learning shines when raw data is high-dimensional (images, text, audio) and you have enough samples for the network to learn features auto

---

## 4. What inspired the design of neural networks?

- The intricate dance of bees
- The workings of the human brain
- The layout of computer circuits
- The structure of cities

**Answer:** The workings of the human brain  
The original inspiration was biological neurons and layered processing in the cortex (McCulloch–Pitts, Rosenblatt’s perceptron, later multilayer networks). Modern nets are only loosely analogous.

---

## 5. What constitutes the basic architecture of a neural network?

- Input and output, that’s it
- Input, hidden, and output layers
- Just a bunch of random numbers
- A mix of magic and pixie dust

**Answer:** Input, hidden, and output layers  
A basic feed-forward net has an input layer (raw features), one or more hidden layers (learned representations), and an output layer (predictions). “Deep” usually means multiple hidden layers.

---

## 6. How do neurons in a neural network function?

- They generate electricity to power the network
- By yelling at each other
- They gossip to share data
- Each acts as a small processor, detecting patterns

**Answer:** Each acts as a small processor, detecting patterns  
An artificial neuron computes a weighted sum of its inputs, applies a nonlinearity (activation), and passes the result forward. Stacked together they detect increasingly abstract patterns.

---

## 7. In the context of deep learning, what does a hidden layer do?

- It hides all the secrets
- It performs intermediate processing and pattern detection
- It takes a break when no one is watching
- It plays hide and seek with the input layer

**Answer:** It performs intermediate processing and pattern detection  
Hidden layers transform the representation: early layers capture simple features, later layers combine them into more abstract ones. That intermediate computation is what makes the network “deep.”

---

## 8. What is the primary use of the sigmoid activation function?

- To convert input values to probabilities between 0 and 1
- To model probabilities in logistic regression
- To play music when the neurons activate
- For binary classification problems in the output layer

**Answer:** To convert input values to probabilities between 0 and 1  
Sigmoid maps any real number to the open interval (0, 1). That is why it is used as the output of logistic regression and as the output layer for binary classification (the other two serious options are valid *uses* of that property).

---

## 9. In the insurance prediction example, what roles do 'Age' and 'Education' play?

- They are used to calculate insurance premiums in the cafeteria
- They help fire the 'Awareness' neuron in a hidden layer
- They are irrelevant to the neural network's decision
- They determine the final decision directly

**Answer:** They help fire the 'Awareness' neuron in a hidden layer  
In the typical insurance-example walkthrough, Age and Education are input features whose weighted combination (plus bias) can activate a hidden neuron that the instructor labels conceptually as “Awareness” (or similar). They do not decide the

---

## 10. What does the tanh activation function output range indicate?

- The range strictly includes positive integers
- The range is -1 to 1, offering a wider scope than sigmoid
- The range is 0 to 1, similar to sigmoid
- It predicts whether it will rain or not

**Answer:** The range is -1 to 1, offering a wider scope than sigmoid  
tanh is zero-centered and spans (-1, 1), which often gives slightly better gradient flow than sigmoid’s (0, 1) range.

---

## 11. How does Leaky ReLU address the problem of dead neurons?

- By reviving dead neurons with electric shocks
- By giving them a tiny bit of coffee
- By completely shutting down inactive neurons
- By allowing a small, non-zero gradient when the unit is not active

**Answer:** By allowing a small, non-zero gradient when the unit is not active  
Standard ReLU outputs exactly 0 for negative inputs, so the gradient is 0 and the neuron can “die.” Leaky ReLU uses a small slope (e.g. 0.01x) on the negative side so a tiny gradient still flows.

---

## 12. Why are activation functions crucial in neural networks?

- They are not necessary; networks work better without them
- They decide what colour the neural network will be
- They introduce non-linearity, helping to solve real-world problems
- They simplify calculations to basic arithmetic

**Answer:** They introduce non-linearity, helping to solve real-world problems  
A stack of linear layers is still just one linear transformation. Activation functions let the network approximate non-linear decision surfaces that appear in real data.

---

## 13. What function does a neuron serve in a neural network?

- Simply adds up all the inputs and outputs them directly
- Acts as a pass-through device without modification
- Applies a weight to the input and uses an activation function to determine the output
- Tastes all the data to see if it's sweet or sour

**Answer:** Applies a weight to the input and uses an activation function to determine the output  
A neuron computes \(\sum w_i x_i + b\) and then passes the result through an activation \(f(\cdot)\). That combination is the basic computational unit.

---

## 14. What is the simplest form of a neural network often likened to?

- Logistic regression
- A complex algorithm
- A biological neuron in the brain
- A very small calculator

**Answer:** Logistic regression  
A single neuron that uses a sigmoid activation and a binary cross-entropy loss is mathematically equivalent to logistic regression. That is why a one-neuron network is often called the simplest neural net.

---

## 15. What distinguishes a multilayer perceptron (MLP) from a simple perceptron?

- It can bake cookies on Sundays
- It has no hidden layers and no activation functions
- It can only classify linearly separable data
- It uses hidden layers and non-linear activation functions

**Answer:** It uses hidden layers and non-linear activation functions  
A plain perceptron has no hidden layer and can only separate linearly separable data. An MLP adds one or more hidden layers plus non-linear activations, so it can learn more complex functions.

---

## 16. Which activation function is used primarily in the output layer for multi-class classification problems?

- ReLU
- A function that tells good jokes
- Softmax
- Sigmoid

**Answer:** Softmax  
Softmax turns a vector of raw scores into a probability distribution that sums to 1 across classes. It is the standard output activation for multi-class classification.

---

## 17. What is the advantage of using ReLU activation function?

- It only activates when the network is idle
- It ensures all neurons are awake by 9 AM
- It's slow but highly accurate
- It’s fast to calculate and helps with introducing non-linearity

**Answer:** It’s fast to calculate and helps with introducing non-linearity  
ReLU is just \(\max(0, x)\)—cheap to compute—and it still injects the non-linearity the network needs. It also reduces the vanishing-gradient problem that sigmoid/tanh suffer from.

---

## 18. Why might you use torch.no_grad in PyTorch?

- To temporarily stop calculating gradients
- To stop using GPU for math operations
- To make your code run faster by not calculating gradients
- To give your gradients a break

**Answer:** To temporarily stop calculating gradients  
(and, as a direct result, to make the code run faster / use less memory)

---

## 19. What is a tensor in PyTorch?

- A special tool for visualizing data
- A new coffee flavour
- A type of function used for optimization
- A general term for scalars, vectors, matrices, etc.

**Answer:** A general term for scalars, vectors, matrices, etc.

---

## 20. What is the advantage of using PyTorch tensors over NumPy arrays?

- Tensors can fly
- Tensors can leverage GPU acceleration
- Numpy arrays are outdated
- Tensors support n dimensions whereas NumPy arrays do not

**Answer:** Tensors can leverage GPU acceleration

---

## 21. What is a matrix typically used for in neural networks?

- To decorate the background of the network
- For efficient weights multiplication with outputs from the previous layer
- To tally scores in gaming applications
- To store and organize user data

**Answer:** For efficient weights multiplication with outputs from the previous layer

---

## 22. What must be true for matrix multiplication to be feasible?

- The number of columns in the first matrix must equal the number of rows in the second
- Both matrices must contain the same number of elements
- The matrices should be good friends
- The matrices must be square

**Answer:** The number of columns in the first matrix must equal the number of rows in the second

---

## 23. What is the chain rule used for in machine learning?

- To lock down the parameters during training
- To keep the training on schedule
- To compute derivatives in functions composed of multiple functions
- To chain models together

**Answer:** To compute derivatives in functions composed of multiple functions

---

## 24. Why are GPUs popular for deep learning?

- They provide slower computation speeds
- They can display cool graphics while training
- They are cheaper than CPUs
- They enable parallel processing, speeding up matrix operations

**Answer:** They enable parallel processing, speeding up matrix operations

---

## 25. What is the purpose of the view() method in PyTorch?

- To print the tensor to the console
- To check if the tensor has a good view
- To visualize the tensor in 3D
- To change the tensor's shape

**Answer:** To change the tensor's shape

---

## 26. What does the autograd feature of PyTorch do?

- It automatically calculates gradients
- It manually calculates gradients
- It automatically computes the square of the weights matrix
- It grades your code automatically

**Answer:** It automatically calculates gradients

---

## 27. How can tensors be created directly on a GPU in PyTorch?

- By using np.array
- By using torch.gpu_tensor
- Using the torch.Tensor constructor with device argument
- By shouting into the microphone

**Answer:** Using the torch.Tensor constructor with device argument

---

## 28. Which one of the following is the common function used as a cost function for regression problems?

- Mean Absolute Error (MAE)
- Log Loss
- Mean Squared Error (MSE)
- Return on Investment (ROI)

**Answer:** Mean Squared Error (MSE)

---

## 29. What is the purpose of training a neural network?

- To find the right weights that minimize the error in predictions
- To prepare the network for a marathon
- To increase the size of the network
- To make the network run faster

**Answer:** To find the right weights that minimize the error in predictions

---

## 30. What is the role of the learning rate in gradient descent?

- It specifies the number of layers in the network
- It determines the size of the input data
- It sets the pace at which the network learns new jokes
- It controls how much the weights adjust with each update

**Answer:** It controls how much the weights adjust with each update

---

## 31. What is the main benefit of using gradient descent in training neural networks?

- To find the optimal weights that result in minimal prediction error
- To make training sessions longer
- To create gradients that can be used as desktop wallpapers
- To increase the network's data storage capacity

**Answer:** To find the optimal weights that result in minimal prediction error

---

## 32. What does one epoch in neural network training signify?

- Feeding all records in the dataset through the network once
- Feeding one mini-batch of the dataset through the network once
- A coffee break for the network administrator
- One backward pass for a mini batch

**Answer:** Feeding all records in the dataset through the network once

---

## 33. What does the backpropagation process primarily adjust in a neural network?

- The input data format
- The background color of the network diagrams
- The network's layout and structure
- The weights of the network based on error gradients

**Answer:** The weights of the network based on error gradients

---

## 34. Which method is known for its high variance in updates due to its stochastic nature?

- Mini-Batch Gradient Descent
- Stochastic Gradient Descent
- Batch Gradient Descent
- Predictable Gradient Descent

**Answer:** Stochastic Gradient Descent

---

## 35. Why might batch gradient descent not be ideal for very large datasets?

- It is too fast and causes overheating
- It requires the entire dataset in memory, which can be impractical
- It can only handle small, unimportant data
- It doesn't adjust weights accurately

**Answer:** It requires the entire dataset in memory, which can be impractical

---

## 36. How does mini-batch gradient descent differ from stochastic gradient descent?

- Mini-batch is slower than SGD
- SGD is just a guesswork strategy
- Mini-batch uses a subset of data, whereas SGD uses a single data point per update
- Mini-batch requires the entire dataset in memory

**Answer:** Mini-batch uses a subset of data, whereas SGD uses a single data point per update

---

## 37. Which gradient descent method uses the entire dataset for each update?

- Lazy Gradient Descent
- Batch Gradient Descent
- Mini-Batch Gradient Descent
- Stochastic Gradient Descent (SGD)

**Answer:** Batch Gradient Descent

---

## 38. What is nn.Module in PyTorch?

- A function to calculate gradients
- A base class for all neural network modules
- A Python package for mathematical operations
- A specific type of neural network layer

**Answer:** A base class for all neural network modules

---

## 39. What advantage does Binary Cross Entropy have over MSE in binary classification?

- It is less computationally intensive
- It penalizes high confidence errors, aiding in global minimum discovery
- It aligns with non-probabilistic outputs
- It can predict the future

**Answer:** It penalizes high confidence errors, aiding in global minimum discovery

---

## 40. What is the purpose of using DataLoader in PyTorch?

- To load data from the disk into memory
- To create batches from the dataset for training
- To feed your network samosas and dosas
- To clean the data automatically

**Answer:** To create batches from the dataset for training

---

## 41. Why is Binary Cross Entropy used in binary classification problems?

- It only works with non-binary outcomes
- It produces a non-convex cost surface
- It ensures the network never makes mistakes
- It gives a smooth, convex surface for the cost function

**Answer:** It gives a smooth, convex surface for the cost function

---

## 42. What is the primary use of the Categorical Cross Entropy function?

- It is used for multi-class classification problems
- It is specifically designed for two-class classification
- It is used for regression problems
- It turns into a pumpkin at midnight

**Answer:** It is used for multi-class classification problems

---

## 43. What does subclassing nn.Module allow you to do?

- Define your own neural network architecture
- Increase the speed of computations
- Modify Python's internal modules
- Hack into the mainframe

**Answer:** Define your own neural network architecture

---

## 44. What does calling model(train_data) function do in PyTorch?

- It makes coffee while training
- It internally calls the forward method on your subclass
- It prints the training data
- It will train the model and then evaluate it on a validation set

**Answer:** It internally calls the forward method on your subclass

---

## 45. Why is RMSProp particularly effective in scenarios with noisy gradients?

- It sings a song to calm the noise
- It smooths out oscillations and aids in faster convergence
- It amplifies the noise for better clarity
- It translates noise into actionable insights

**Answer:** It smooths out oscillations and aids in faster convergence

---

## 46. What advantage does using Gradient Descent with momentum have over standard Gradient Descent?

- It takes longer to converge
- It's great for downhill racing
- It helps escape small local minima and flat regions more effectively
- It only works in theoretical models

**Answer:** It helps escape small local minima and flat regions more effectively

---

## 47. How does momentum affect the path of Gradient Descent in optimization?

- It smooths out oscillations and leads to more stable optimization
- It increases oscillations in steep regions
- It choreographs a dance routine
- It makes the path more unpredictable

**Answer:** It smooths out oscillations and leads to more stable optimization

---

## 48. What is a key feature of RMSProp in handling gradients?

- Completely eliminates gradient noise
- Stops gradient updates when small
- Adapts learning rates using mean squared gradients
- Reduces learning rate exponentially

**Answer:** Adapts learning rates using mean squared gradients

---

## 49. What is the purpose of momentum in Gradient Descent?

- To add dramatic effect to presentations
- To eliminate the need for gradients
- To accelerate convergence by building on past gradients
- Overcome local variations by aggregating past gradients, enabling smoother and faster convergence in optimization

**Answer:** Overcome local variations by aggregating past gradients, enabling smoother and faster convergence in optimization

---

## 50. What distinguishes Adam from other optimizers like RMSProp?

- Adam does not use any form of momentum
- Adam combines the benefits of momentum and RMSProp for updates
- It is less efficient than other optimizers
- Adam demands a higher salary

**Answer:** Adam combines the benefits of momentum and RMSProp for updates

---

## 51. How does the decay factor (β) influence EWMA?

- It has no impact on the memory of the system
- Higher values give longer memory to past data
- It decides what data to remember on weekends
- Lower values lead to a longer memory

**Answer:** Higher values give longer memory to past data

---

## 52. What advantage does Exponentially Weighted Moving Average (EWMA) offer in data smoothing?

- It ensures the data is stylishly up-to-date
- It disregards any outliers automatically
- It provides a clear emphasis on recent data, helping to smooth out short-term fluctuations and highlight longer-term trends
- It accentuates the smallest values in the dataset

**Answer:** It provides a clear emphasis on recent data, helping to smooth out short-term fluctuations and highlight longer-term trends

---

## 53. What are the main components that Adam tracks for optimizing updates?

- The least and most frequent gradients
- The mood swings of gradients
- Only the mean gradients
- Both the mean and squared gradients

**Answer:** Both the mean and squared gradients

---

## 54. How does the momentum coefficient (β) impact the Gradient Descent with momentum?

- It updates social media statuses
- It has no effect on the optimization process
- It reduces the influence of past gradients
- It controls how much previous gradients influence the current update

**Answer:** It controls how much previous gradients influence the current update

---

## 55. What role do gamma and beta play in batch normalization?

- They learn the optimal scale and mean for each feature
- They decide the network’s bedtime
- They adjust the mean and variance of inputs
- They determine the dropout ratio

**Answer:** They learn the optimal scale and mean for each feature

---

## 56. How does adding a penalty to the cost function help in regularization?

- It fines the model for being late
- It enhances the model's performance on training data
- It penalizes large weights to prevent overfitting
- It increases the cost of computation

**Answer:** It penalizes large weights to prevent overfitting

---

## 57. Which regularization technique is specifically designed to add robustness to model initialization?

- Random Initialization
- Batch Normalization
- Early Stopping
- Dropout Regularization

**Answer:** Batch Normalization

---

## 58. How does L1 regularization differ from L2 regularization?

- L1 is also known as Paratha Regression; L2 as Lassi Regression
- L1 adds a penalty based on the square of weights; L2 is based on the absolute value
- L1 adds a penalty based on the absolute value of weights; L2 is based on the square
- L1 adds momentum whereas L2 adds a square of momentum

**Answer:** L1 adds a penalty based on the absolute value of weights; L2 is based on the square

---

## 59. What parameter is crucial in implementing early stopping?

- Stubbornness
- Patience
- Dropout rate
- Learning rate

**Answer:** Patience

---

## 60. What is the primary purpose of regularization in machine learning models?

- To decorate the model with fancy mathematical terms
- To prevent overfitting by ensuring the model performs well on unseen data
- To prevent overfitting by reducing the model's performance on the training data
- To increase the complexity of the model

**Answer:** To prevent overfitting by ensuring the model performs well on unseen data

---

## 61. Why is early stopping used during model training?

- To continue training until the model overfits
- To take a break for coffee
- To increase the number of training iterations
- To stop training when no further improvement is observed

**Answer:** To stop training when no further improvement is observed

---

## 62. What does the dropout ratio signify in dropout regularization?

- The dropout party percentage
- The percentage of neurons to drop during training
- The percentage of training data to ignore
- The percentage of test data to evaluate

**Answer:** The percentage of neurons to drop during training

---

## 63. Which regularization technique involves dropping neurons during training?

- L1 Regularization
- L2 Regularization
- Dropout Regularization
- Sleep Regularization

**Answer:** Dropout Regularization

---

## 64. What effect does batch normalization have on model training?

- It bakes the model to perfection
- It prolongs training time
- It allows for higher learning rates and reduces training time
- It decreases model accuracy

**Answer:** It allows for higher learning rates and reduces training time

---

## 65. What is a key drawback of GridSearchCV?

- It insists on exhaustive partying
- It does not use cross-validation
- It is computationally expensive for large hyperparameter spaces
- It is less accurate than RandomSearchCV

---

## 66. What distinguishes hyperparameters from model parameters?

- Hyperparameters are adjusted during training
- Hyperparameters decide the model's sense of humour
- Hyperparameters are set before training and influence the learning process
- Hyperparameters are derived from the training data

**Answer:** Hyperparameters are set before training and influence the learning process

---

## 67. What technique does Optuna use to optimize hyperparameters?

- Exhaustive parameter search
- Bayesian optimization
- Random sampling
- Trial-and-error storytelling

**Answer:** Bayesian optimization

---

## 68. Which method is more suitable and efficient for tasks with large hyperparameter search spaces?

- GridSearchCV
- Hyperparameter Lottery
- Optuna
- RandomSearchCV

**Answer:** Optuna

---

## 69. Simple explanation:

- Hyperparameters → chosen before training by us.
- Example: learning_rate, max_depth, n_estimators
- Model parameters → learned automatically from the training data.
- Example: weights and biases in a neural network.

---

## 70. How does RandomSearchCV improve efficiency over GridSearchCV?

- It flips a coin for decisions
- It eliminates the need for cross-validation
- It tries every possible parameter combination
- It searches only a random subset of parameter combinations

**Answer:** It searches only a random subset of parameter combinations

---

## 71. Why is effective hyperparameter tuning important?

- It determines the size of the dataset
- It ensures the model looks stylish
- It reduces the model’s complexity
- It prevents overfitting or underfitting

**Answer:** It prevents overfitting or underfitting

---

## 72. What is the primary goal of hyperparameter tuning?

- To adjust the model’s weights
- To determine the number of epochs
- To make the model hum a tune
- To optimize model performance by selecting the best hyperparameter values

**Answer:** To optimize model performance by selecting the best hyperparameter values

---

## 73. What scenarios benefit most from transfer learning?

- Tasks with large datasets and plenty of resources
- Scenarios with limited data where starting from scratch is impractical
- Modelling memes for fun
- High-complexity problems requiring novel solutions

**Answer:** Scenarios with limited data where starting from scratch is impractical

---

## 74. How do padding and strides influence CNN operations?

- They control output size and computation speed
- They adjust the weights of the network
- They help the CNN jog efficiently
- They increase the dataset size

**Answer:** They control output size and computation speed

---

## 75. What does transfer learning primarily help with?

- Replacing existing datasets
- Letting the model learn on vacation
- Training a model faster by leveraging pre-trained models
- Simplifying CNN architecture

**Answer:** Training a model faster by leveraging pre-trained models

---

## 76. What is the primary purpose of data augmentation in CNNs?

- To increase model complexity
- To simplify training
- To rotate the training dataset for fun
- To increase the diversity of the training dataset and enhance generalization

**Answer:** To increase the diversity of the training dataset and enhance generalization

---

## 77. What challenges do CNNs face with scale and rotation in images?

- They hire interns for the task
- They cannot handle scale and rotation without diverse training data or data augmentation
- They require high computational power for scale and rotation
- CNNs naturally handle all scales and rotations

**Answer:** They cannot handle scale and rotation without diverse training data or data augmentation

---

## 78. Which of the following is a common data augmentation technique?

- Rotation, flipping, and scaling
- Removing noisy data
- Adding new labels to the dataset
- Adding dramatic lighting effects

**Answer:** Rotation, flipping, and scaling

---

## 79. Why are pooling layers used in CNNs?

- To make a splash in the data
- To adjust kernel size
- To reduce spatial dimensions while retaining essential information
- To extract spatial features

**Answer:** To reduce spatial dimensions while retaining essential information

---

## 80. What are Convolutional Neural Networks (CNNs) particularly good at processing?

- Images
- Tabular data like spreadsheets
- Neural networks on a treadmill
- Sequential data like text

**Answer:** Images

---

## 81. How does transfer learning save time in training?

- By reusing learned features from pre-trained models
- By skipping feature extraction
- By letting the model work overnight
- By training on only a small subset of data

**Answer:** By reusing learned features from pre-trained models

---

## 82. What is the role of kernels (filters) in CNNs?

- To reduce the dimensions of the output
- To extract spatial features like edges and textures
- To make the CNN pop like popcorn
- To adjust the size of the dataset

**Answer:** To extract spatial features like edges and textures

---

## 83. What is a key feature of RNNs (Recurrent Neural Networks)?

- They process data step-by-step and maintain a memory of past information
- They work best for static, non-sequential data
- They can only process images
- They process data without looking back at previous inputs

**Answer:** They process data step-by-step and maintain a memory of past information

---

## 84. In which type of RNN does the model generate a sequence from a single input?

- Many-to-One RNN
- One-to-Many RNN
- Many-to-Many RNN
- None of the above

**Answer:** One-to-Many RNN

---

## 85. What is a key advantage of GRUs (Gated Recurrent Units) over LSTMs?

- GRUs are not suited for sequential data
- GRUs have more memory cells than LSTMs
- GRUs combine both long and short-term memory into one cell, making them more efficient
- GRUs are less efficient than LSTMs

**Answer:** GRUs combine both long and short-term memory into one cell, making them more efficient

---

## 86. What is the main purpose of BERT in NLP?

- To generate random numbers
- To generate contextual embeddings for a sentence as well as individual tokens in that sentence
- To classify images
- To generate next word predictions

**Answer:** To generate contextual embeddings for a sentence as well as individual tokens in that sentence

---

## 87. What is a key feature of multi-headed attention in Transformers?

- It makes models more efficient
- It reduces the model’s ability to understand complex patterns
- It allows Transformers to capture multiple attention patterns simultaneously
- It generates multiple input sequences

**Answer:** It allows Transformers to capture multiple attention patterns simultaneously

---

## 88. What is the main function of the decoder in Transformer models?

- To classify images
- To generate the output sequence step-by-step
- To translate words to speech
- To encode input sequences

**Answer:** To generate the output sequence step-by-step

---

## 89. What are the two primary components of a Transformer architecture?

- Encoder and Decoder
- Input and Output
- Encoder and Generator
- Layer and Model

**Answer:** Encoder and Decoder

---

## 90. Which equation demonstrates the use of word embeddings?

- Water - Ice = Liquid
- Apple + Banana = Fruit
- Car + Fast = Speed
- King - man + woman = Queen

**Answer:** King - man + woman = Queen

---

## 91. Which of the following is a popular technique for creating static word embeddings?

- ReLU
- GPT-3
- Word2vec
- Linear Regression

**Answer:** Word2vec

---

## 92. What is the purpose of the encoder in Transformer architecture?

- To generate a contextual embedding for each word (token)
- To encode input sequences
- To predict the next word in a sequence
- To process the output sequence

**Answer:** To generate a contextual embedding for each word (token)

---

## 93. What does the attention mechanism in Transformers allow?

- To ignore irrelevant parts of the input
- To generate random outputs
- To generate endless sequences
- To focus on relevant parts of the input sequence for each output

**Answer:** To focus on relevant parts of the input sequence for each output

---

## 94. What is the main purpose of word embeddings in NLP?

- To translate the meaning from one language to another
- To represent a word in a numeric format capturing its semantic meaning
- To translate words into images
- To make cats appear in your videos

**Answer:** To represent a word in a numeric format capturing its semantic meaning

---

## 95. What is the key innovation introduced by the Transformer architecture?

- Magic Spells from Hogwarts
- Self Attention Mechanism
- Recurrent Connections
- Convolutional Layers

**Answer:** Self Attention Mechanism  
Transformers replace recurrence with self-attention so every token can look at every other token in one step.

---

## 96. Why is it useful to use a 'confusion matrix' in classification problems?

- It helps decide the number of neurons in the network
- It reduces the complexity of neural networks
- It helps to evaluate the accuracy, precision, and recall of the model
- You don't have to worry about convincing anyone, it will confuse them.

**Answer:** It helps to evaluate the accuracy, precision, and recall of the model  
A confusion matrix counts TP/FP/TN/FN. From that you get accuracy, precision, recall, F1.

---

## 97. In the context of neural networks, what is a 'perceptron'?

- It's similar to Doctor's prescription
- Individual Perception that the neurons have.
- A function used to calculate the error between predicted and actual values
- The simplest neural network that classifies linearly separable data

**Answer:** The simplest neural network that classifies linearly separable data  
A perceptron is one neuron (weighted sum + step/sigmoid). It only separates linearly separable classes.

---

## 98. Why are Transformers faster than RNNs for sequence tasks?

- They require fewer data samples
- They process inputs in parallel
- They drink cutting chai before processing
- Use of traditional convolutional layers

**Answer:** They process inputs in parallel  
RNN steps are sequential. Attention over a sequence is parallelizable, so Transformers train much faster on GPUs.

---

## 99. How does data augmentation help improve a deep learning model?

- By lowering the number of epochs required
- By creating variations of the input data to improve model generalization
- By turning on the deep focus mode
- By increasing the batch size

**Answer:** By creating variations of the input data to improve model generalization  
Flips, crops, rotations, etc. add diversity so the model overfits less.

---

## 100. What does ‘padding’ do in convolutional layers?

- Reduces the size of feature maps in the network
- Preserves input dimensions during convolution
- Increases the size of the output layer
- Give a pat on the shoulders of the neurons that are performing well.

**Answer:** Preserves input dimensions during convolution  
Zero-padding (especially “same” padding) keeps feature-map height/width from shrinking every layer.

---

## 101. What does the 'ReLU' activation function do?

- Converts input values into a probability distribution
- Limits the output to values between -1 and 1
- Applies a smooth curve to the output
- Introduces non-linearity by outputting the positive part of the input

**Answer:** Introduces non-linearity by outputting the positive part of the input  
\(\mathrm{ReLU}(x)=\max(0,x)\).

---

## 102. What is the key advantage of using 'dropout' in neural network training?

- It helps neurons perform better under pressure
- By dropping out neurons can relax and feel energized
- It randomly drops neurons during training to prevent overfitting
- It increases the number of epochs

**Answer:** It randomly drops neurons during training to prevent overfitting  
Each step some units are zeroed so the net cannot rely on a few co-adapted neurons.

---

## 103. What is the main advantage of using 'early stopping' during training?

- Prevents the model from overfitting by halting training at the right time
- Speeds up training by skipping unimportant epochs
- Reduces the number of neurons in the network
- Increases the number of layers dynamically

**Answer:** Prevents the model from overfitting by halting training at the right time  
Stop when validation metric stops improving (patience), keep the best checkpoint.

---

## 104. Which of the following methods helps in hyperparameter tuning to find the optimal combination of parameters?

- Hyperactive Search
- GridSearchCV
- Normalization
- Sigmoid

**Answer:** GridSearchCV  
It searches a specified grid of hyperparameter combos with cross-validation. (Random/Optuna are alternatives; “Hyperactive Search” is fake.)

---

## 105. In transfer learning, what is typically done with pre-trained models?

- Fine-tune them for new tasks with minimal data
- Destroy them to avoid data overuse
- Models are transferred in a gift box from on place to another
- Train them from scratch using new data

**Answer:** Fine-tune them for new tasks with minimal data  
Keep pretrained weights, adapt the head (and maybe later layers) on your smaller dataset.

---

## 106. Which of these methods is used to avoid overfitting in a neural network?

- Put a neural network on a diet so that it can reduce its weight and clothes do not overfit
- Regularization
- By storing the dataset in a large hard disk
- Activation functions

**Answer:** Regularization  
L1/L2, dropout, early stopping, augmentation, etc. Diet/hard-disk/activations are not the answer.

---

## 107. What does a 'cost function' in machine learning represent?

- The number of neurons used in a layer
- The error or difference between predicted and actual outputs
- The efficiency of a neural network's hardware
- The dollar cost of your cloud bill for machine learning training

**Answer:** The error or difference between predicted and actual outputs  
Cost/loss (MSE, cross-entropy, …) measures how wrong the predictions are.

---

## 108. Which of the following describes a common issue with deep learning models when they fit the training data too well but fail on unseen data?

- Overfitting
- Underfitting
- It’s like cooking the perfect dosa at home but burning it at the street-side tawa
- Convergence

**Answer:** Overfitting  
Great on train, poor on unseen data.

---

## 109. Which of the following is a key benefit of using GPUs in neural network training?

- The key benefit is that it makes NVIDIA stock holders rich
- Higher clock speed for better CPU performance
- They store more data for each epoch
- Faster parallel processing of matrix multiplications

**Answer:** Faster parallel processing of matrix multiplications  
Training is mostly big GEMMs; GPUs have thousands of cores for that.

---

## 110. What is ‘L1 regularization’ also known as?

- Dropout
- Ridge regression
- Lasso regression
- Data augmentation

**Answer:** Lasso regression  
L1 \(\lambda\sum|w|\). Ridge is L2.

---

## 111. What is the role of the 'stride' in convolutional operations?

- It decides how many layers the network will have
- It adjusts the learning rate during backpropagation
- It sets the bench mark for the strike rate
- It determines how far the filter moves during the convolution process

**Answer:** It determines how far the filter moves during the convolution process  
Stride \(s\): filter jumps \(s\) pixels; \(s>1\) downsamples.

---

## 112. Which of the following optimizers is a combination of momentum and RMSProp?

- RMSprop
- Adam
- Adagrad
- SGD

**Answer:** Adam  
First moment ≈ momentum, second moment ≈ RMSProp, plus bias correction.

---

## 113. What role does pooling play in a CNN?

- It increases the size of the input data.
- It starts the fun in the swimming pool
- It selects which layer to train next.
- It reduces the spatial dimensions of the data while retaining important features.

**Answer:** It reduces the spatial dimensions of the data while retaining important features  
Max/avg pool downsamples; strongest (or average) response is kept.

---

## 114. Which optimizer helps the model escape local minima?

- Momentum-based Gradient Descent
- Leaky ReLU Activation
- Pushpa-2 optimizer
- Standard Gradient Descent

**Answer:** Momentum-based Gradient Descent  
Velocity can carry parameters through small local minima and flat regions. Standard GD has no inertia. Leaky ReLU is an activation; Pushpa-2 is a joke.

---

## 115. What does the term 'gradient descent' refer to in neural network training?

- A type of activation function used for binary classification
- A way to prevent overfitting by scaling data
- A method for updating weights to minimize error
- A technique for reducing the number of layers

**Answer:** A method for updating weights to minimize error  
\(w \leftarrow w - \eta\,\partial L/\partial w\).

---

## 116. Why is the 'softmax' function typically used in the output layer of a neural network?

- It reduces the dimensionality of the input data
- It checks for overfitting during training
- It converts outputs into a probability distribution for classification
- It softens the character of the neuron.

**Answer:** It converts outputs into a probability distribution for classification  
Softmax → values in \((0,1)\) that sum to 1 across classes.

---

## 117. What is the purpose of Batch Normalization in a neural network?

- To complete the task quickly and log off for the day.
- To normalize the layer inputs for improved stability
- To add dropout layers to prevent overfitting
- It is a breathing technique that helps neural network stay calm and balanced

**Answer:** To normalize the layer inputs for improved stability  
Per-batch standardize, then learn \(\gamma,\beta\). Enables higher LR and more stable training.

---

## 118. Which type of neural network is best suited for image-related tasks?

- Convolutional Neural Network (CNN)
- Decision Trees
- Recurrent Neural Network (RNN)
- Superstar Versatile Mannerism(SVM)

**Answer:** Convolutional Neural Network (CNN)  
Shared local filters suit images. RNNs are for sequences; trees/SVM are not deep image nets. “SVM” joke option is not a neural net.

---

## 119. How do Transformers handle different positions of words in the input data?

- Using a fixed positional encoding
- By playing a random guessing game.
- Through a unique marker for each position
- Positional embeddings add context

**Answer:** Using a fixed positional encoding  
(Also: learned positional embeddings.) Transformers have no recurrence, so they add position info (sin/cos encodings or learned embeddings). “Unique marker” is vague; guessing is a joke.

---

## 120. What is the key feature of 'Adam' optimizer?

- It combines momentum and RMSprop for more efficient training
- It focuses only on the learning rate
- It resets the weights at each epoch
- Eating apple and sleeping.

**Answer:** It combines momentum and RMSprop for more efficient training  
Same idea as Q18.

---

## 121. Which of the following is NOT a hyperparameter of neural network training?

- Weight initialization
- Learning rate
- Number of epochs
- Neuron Neutral function

**Answer:** Neuron Neutral function  
Not a real hyperparameter. Learning rate and epochs clearly are. Weight initialization method/scheme is also typically treated as a hyperparameter; “Neuron Neutral function” is the nonsense option.

---

## 122. What are the two main components in a Transformer block?

- Convolution and Pooling
- Hero and Villain like every Bollywood movie
- Hidden and Output Layers
- Attention and Feed-Forward Network

**Answer:** Attention and Feed-Forward Network  
Each Transformer block: multi-head attention (+ residual/norm) then a position-wise MLP (+ residual/norm).

---

## 123. Which of the following is the main purpose of activation functions in neural networks?

- To speed up the training process
- To introduce non-linearity to the network
- To add more layers of makeup to the network
- To ensure neurons don't fall asleep on the job

**Answer:** To introduce non-linearity to the network  
Without them, stacked layers collapse to one linear map.

---

## 124. Which activation function is typically used for multi-class classification problems?

- Tanh
- ReLU
- Sigmoid
- Softmax

**Answer:** Softmax  
Multi-class output layer. Sigmoid is binary; ReLU/tanh are hidden activations.

---

## 125. What is the main purpose of Recurrent Neural Networks (RNNs) in sequence modeling?

- Process fixed input-output data
- Increase depth without complexity
- Handle sequential data with memory
- To deposit money into an RD on your behalf.

**Answer:** Handle sequential data with memory  
Hidden state \(h_t = f(h_{t-1}, x_t)\) carries the past.

---

## 126. In the context of CNNs, what does a kernel do?

- Compresses the data to increase training speed
- Extracts features like edges and textures from input data
- It helps to get rid of negative people in your life.
- Converts images into data points

**Answer:** Extracts features like edges and textures from input data  
The kernel/filter slides and detects local patterns.

---

## 127. You place a tensor on GPU at creation time by passing device:

- np.array creates a NumPy array on CPU, not a GPU tensor.
- There is no torch.gpu_tensor.
- Shouting does nothing.

---

