% main.m

%% Initialization

% Set up file paths
base_dir = pwd;  % Get the current working directory

train_csv_path = readtable('trainingData.csv');
test_csv_path = readtable('testData.csv');


% Load Data
[train_x, train_y, valid_x, valid_y, test_x, test_y] = loadData(train_csv_path, test_csv_path);

% Initialize results array
results = [];

% Initialize model
encode_dnn_model = EncoderDNN();  % Ensure your model is initialized correctly in MATLAB
% layers_POS = encode_dnn_model.pos();
% disp(layers_POS);



% Set flags for training and prediction
encode_dnn_model.Train_AE = true;       % Train Autoencoder
encode_dnn_model.Train_Location = true; % Train Position Model
encode_dnn_model.Train_Floor = true;    % Train Floor Model
encode_dnn_model.Run_Location = true;
encode_dnn_model.Run_Floor = true;

    % Start timer for training
    start = tic;
  
    %% Train the model
    encode_dnn_model = encode_dnn_model.fit(train_x, train_y, valid_x, valid_y);
    
    % End timer for training
    elapsed_time = toc;
    
    %% Evaluate the model on the test set
    [floor_right, x_error, y_error, mean_error] = encode_dnn_model.error(test_x, test_y);

    % Extract floor accuracy
    correct_floors = floor_right;  % ✅ It's already the correct count
    total_samples = 3951.0;  % Total test samples
    floor_accuracy = (correct_floors / total_samples) * 100;    
 
    % Display floor accuracy, building accuracy and training time
    fprintf('Floor accuracy             : %.2f%% \n', floor_accuracy);
    fprintf('X_error                    : %.4f m \n', x_error);
    fprintf('Y_error                    : %.4f m \n', y_error);
    fprintf('Mean Positioning Error     : %.4f m \n', mean_error);
    fprintf('Training time              : %.2f seconds\n', elapsed_time);
    