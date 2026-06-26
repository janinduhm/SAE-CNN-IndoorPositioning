classdef EncoderDNN
    properties
        normY
        input
        % oneHotDecode
        % oneHotEncode
        encode_layer
        decode_layer
        encoder_model 
        
        encoder_model_128_64 
        bottleneck_model_128_64 

        bottleneck_model 
        Train_AE
        Train_Location
        Train_Floor
        Train_Building
        numClasses = 5; % Assuming 5 classes based on your Dense(5) layers
        AE_floor_bottleneck = '128_64'
        AE_building_bottleneck= '128_64'

        floor_layers= '99-22,66-22,33-22'
        floor_base_model
        floor_model
        
        position_model
        position
        position_valid
        
        building_base_model
        % buildingID_predict_output
        building_model
        
        train_x
        train_y
        normalize_x
        normalize_y
        normalize_valid_x
        
        x_normalize_y
        y_normalize_y
    
        floorID_y
        floorID_valid_y
     
        buildingID_y
        buildingID_valid_y
        
        position_base_model
        % position_predict_output
        
        predict_Building
 
        x_normalize_valid_y
        y_normalize_valid_y
        
        Run_Floor
        Run_Location
        Run_Building
        layers_POS  % <-- This will store the layer graph
       
    end

    methods
        % Constructor
         
        function obj = EncoderDNN()
            % Initialize the normY
            obj.normY = NormY();
            
            % Initialize input layer (992 dimensions)
            obj.input = featureInputLayer(992, 'Name', 'input');
            
            % Encoder layers
            encoderLayers = [
                obj.input
                fullyConnectedLayer(128, 'Name', 'en1')
                reluLayer('Name', 'en1_relu')
                fullyConnectedLayer(64, 'Name', 'en2')
                reluLayer('Name', 'en2_relu')
            ];
            
            % Decoder layers
            decoderLayers = [
                fullyConnectedLayer(128, 'Name', 'de2')
                reluLayer('Name', 'de2_relu')
                fullyConnectedLayer(992, 'Name', 'de1')
                reluLayer('Name', 'de1_relu')

            ];
            
            % Create full autoencoder (input -> decoded output)
            obj.encoder_model_128_64 = [encoderLayers; decoderLayers; regressionLayer('Name', 'output')];
       
            % Create encoder model (input -> bottleneck)
            encoderNet = layerGraph(encoderLayers);
            obj.bottleneck_model_128_64 = dlnetwork(encoderNet);
              
        end
        

        % Preprocessing
                
        function obj = floor(obj)
            % Define model parameters
            obj.AE_floor_bottleneck = '128_64';
            obj.floor_layers = '99-22,66-22,33-22';
            
           
                obj.floor_base_model = obj.bottleneck_model_128_64;
                
                % Create layer graph
                lgraph = layerGraph(obj.floor_base_model);
                
                reshapeLayerObj = reshapeLayer('floor_reshape');
                dropoutLayerObj = dropoutLayer(0.7, 'Name', 'floor_dropout'); % Paper uses 0.7

                % reshapeLayer = reshapeLayer([outputSize(1), 1], 'Name', 'position_reshape');
                lgraph  = addLayers( lgraph , reshapeLayerObj);
                lgraph = addLayers(lgraph, dropoutLayerObj);

                lgraph  = connectLayers(lgraph , obj.floor_base_model.Layers(end).Name, 'floor_reshape');
                lgraph = connectLayers(lgraph, 'floor_reshape', 'floor_dropout');


                % floor prediction branch
                floor_branch = [                    
                    convolution1dLayer(22, 99, 'Name', 'floor_conv1_22', 'Padding', 'same', 'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
                    eluLayer('Name', 'floor_relu1_22')  % Activation after conv1
                    convolution1dLayer(22, 66, 'Name', 'floor_conv2_22', 'Padding', 'same', 'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
                    eluLayer('Name', 'floor_relu2_22')  % Activation after conv2
                    convolution1dLayer(22, 33, 'Name', 'floor_conv3_22', 'Padding', 'same', 'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
                    eluLayer('Name', 'floor_relu3_22')  % Activation after conv3
                    flattenLayer('Name', 'floor_flatten_22')
                    fullyConnectedLayer(5, 'Name', 'floor_fc', 'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
                    
                ];

            
                % Add branches to layer graph
                lgraph = addLayers(lgraph, floor_branch);
              

                % Connect dropout to convolution branches
                lgraph = connectLayers(lgraph, 'floor_dropout', 'floor_conv1_22');

                % Add single output layer
                softmax = softmaxLayer('Name', 'floor_softmax');
                classLayer = classificationLayer('Name', 'floor_output');
                
                lgraph = addLayers(lgraph, softmax);
                lgraph = addLayers(lgraph, classLayer);
                lgraph = connectLayers(lgraph, 'floor_fc', 'floor_softmax');
                lgraph = connectLayers(lgraph, 'floor_softmax', 'floor_output');
                
                obj.floor_model = lgraph;
                analyzeNetwork(obj.floor_model);
        end

        function obj = pos(obj)
        % function obj = pos(obj,AE_model_dir, Train_AE, NO_AE, Train_Location, Run_Location, AE_floor_bottleneck)
        % Define model parameters
            obj.floor_layers = '99-22,66-22,33-22';
         
                obj.position_base_model = obj.bottleneck_model_128_64;

               
                % Create layer graph
                lgraph  = layerGraph(obj.position_base_model);
                % disp(class(obj.layers_POS))

                reshapeLayerObj = reshapeLayer('position_reshape');
                dropoutLayerObj = dropoutLayer(0.7, 'Name', 'position_dropout');

                % reshapeLayer = reshapeLayer([outputSize(1), 1], 'Name', 'position_reshape');
                lgraph  = addLayers( lgraph , reshapeLayerObj);
                lgraph = addLayers(lgraph, dropoutLayerObj);

                lgraph  = connectLayers( lgraph , obj.position_base_model.Layers(end).Name, 'position_reshape');
                lgraph = connectLayers(lgraph, 'position_reshape', 'position_dropout');


                % Position prediction branch
                position_branch = [
                    
                    convolution1dLayer(22, 99, 'Name', 'position_conv1_22', 'Padding', 'same', 'WeightsInitializer','he', 'BiasInitializer','zeros')
                    reluLayer('Name', 'position_relu1')  % Activation after conv1
                    convolution1dLayer(22, 66, 'Name', 'position_conv2_22', 'Padding', 'same', 'WeightsInitializer','he', 'BiasInitializer','zeros')
                    reluLayer('Name', 'position_relu2')  % Activation after conv2
                    convolution1dLayer(22, 33, 'Name', 'position_conv3_22', 'Padding', 'same', 'WeightsInitializer','he', 'BiasInitializer','zeros')
                    reluLayer('Name', 'position_relu3')  % Activation after conv3
                    flattenLayer('Name', 'position_flatten')
                    fullyConnectedLayer(2, 'Name', 'position_fc', 'WeightsInitializer','he', 'BiasInitializer','zeros')
                    softmaxLayer('Name', 'position_softmax')
                    regressionLayer('Name', 'position_output') % Changed to regressionLayer
                    % classificationLayer

                ];
                
                % Add branch to layer graph
                 lgraph  = addLayers( lgraph , position_branch);
                
                % Connect branch to reshape layer
                 % obj.position_model  = connectLayers( lgraph , 'position_reshape', 'position_conv1_22');
                 obj.position_model = connectLayers(lgraph, 'position_dropout', 'position_conv1_22');
                 analyzeNetwork(obj.position_model);       
        end

        function obj = preprocess(obj, train_x, train_y, valid_x, valid_y)
            % Initialize NormY if not already done
            if isempty(obj.normY) || isempty(obj.normY.x_min)
                obj.normY = NormY();
                obj.normY = obj.normY.fit(train_y(:, 1), train_y(:, 2));
            end
          
            
            % Normalize input data
            obj.normalize_x = obj.normalizeX(train_x);
            obj.normalize_valid_x = obj.normalizeX(valid_x);

            % Normalize x coordinate (1st column) and y coordinate (2nd column)
            obj.normY.fit(train_y(:, 1), train_y(:, 2));  % NOT y(:, 2) and y(:, 3)!
            [obj.x_normalize_y, obj.y_normalize_y] = obj.normY.normalizeY(train_y(:, 1), train_y(:, 2));
            
           
            % Floor (3rd column) and Building IDs (4th column)
            obj.floorID_y = train_y(:, 3);   % Python: y[:, 2]
            % obj.buildingID_y = train_y(:, 4); % Python: y[:, 3]
        
            % Repeat for validation data
            [obj.x_normalize_valid_y, obj.y_normalize_valid_y] = ...
                obj.normY.normalizeY(valid_y(:, 1), valid_y(:, 2));
            obj.floorID_valid_y = valid_y(:, 3);
            % obj.buildingID_valid_y = valid_y(:, 4);
        end

        
        % Fit the model (train the model)
        function obj = fit(obj, train_x, train_y, valid_x, valid_y)
            
             % Data preprocessing
            obj = obj.preprocess(train_x, train_y, valid_x, valid_y);  % Preprocess data           
                % 'ValidationData', {obj.normalize_valid_x, obj.longitude_normalize_valid_y}

    
            %########################## Train Autoencoder ##########################
            if obj.Train_AE
           
                % Define encoder and bottleneck models                
                obj.encoder_model = obj.encoder_model_128_64;
                obj.bottleneck_model = obj.bottleneck_model_128_64;
 
                 % Set Loss Function to MSE for Autoencoder
                layers_AE = obj.encoder_model_128_64;

            % Define early stopping parameters (ValidationPatience is MATLAB's equivalent of early stopping patience)
            options = trainingOptions('adam', ...
                'InitialLearnRate', 0.001,...
                'L2Regularization', 1e-5, ...
                'MaxEpochs', 40, ...
                'MiniBatchSize', 66, ...
                'ValidationData', {obj.normalize_valid_x, obj.normalize_valid_x}, ...
                'ValidationPatience', 3, ...  % Early stopping equivalent in MATLAB
                'Plots', 'training-progress', ...
                'Verbose', false);

                % Train the encoder model
                disp(class(layers_AE));
                disp(size(obj.normalize_x));  % Should be [num_samples, 992]
disp(size(obj.normalize_valid_x)); 
assert(size(obj.normalize_x,2) == size(obj.normalize_valid_x,2), ...
    'Mismatch in feature dimensions between training and validation data for autoencoder');


                obj.encoder_model = trainNetwork(obj.normalize_x, obj.normalize_x, layers_AE, options);
                
                
                % Save the trained model (not the architecture blueprint)
                if ~exist('AE_model', 'dir')
                    mkdir('AE_model');
                end

                % First extract the model to a temporary variable
                trainedModel_encoder = obj.encoder_model_128_64;
                trainedModel_bottleneck = obj.bottleneck_model_128_64;
                % Save the trained models
                save(['AE_model/AE_' obj.AE_floor_bottleneck '.mat'], 'trainedModel_encoder');
                save(['AE_model/AE_bottleneck_' obj.AE_floor_bottleneck '.mat'], 'trainedModel_bottleneck');

            end
            
            %########################## Train Location Model ##########################
            if obj.Train_Location
                
                % Initialize position model if empty
                if isempty(obj.position_model)
                    disp('=== Initializing Position Model ===');
                    obj = obj.pos(); % This updates the object
                end
                
                % Verify model exists
                disp('=== Position Model Status ===');
                disp(['Model exists: ', mat2str(~isempty(obj.position_model))]);
                disp(['Model type: ', class(obj.position_model)]);


                obj.position = [obj.x_normalize_y, obj.y_normalize_y];
                obj.position_valid = [obj.x_normalize_valid_y, obj.y_normalize_valid_y];

                % Train the model
                options = trainingOptions('adam', ...
                    'InitialLearnRate', 0.001,...
                    'L2Regularization', 1e-5, ...
                    'MaxEpochs', 40, ...
                    'MiniBatchSize', 66, ...
                    'ValidationData', {obj.normalize_valid_x, obj.position_valid}, ...
                    'ValidationPatience', 3, ...  % Early stopping equivalent in MATLAB
                    'Plots', 'training-progress', ...
                    'Verbose', false);


                % disp(size(obj.normalize_x))  % should be [features x batch]


                % Train the position model
                obj.position_model = trainNetwork(obj.normalize_x, obj.position, obj.position_model, options);

                if ~exist('Location_model', 'dir')
                    mkdir('Location_model');
                end
                                
               
                % First extract the model to a temporary variable
                trainedModel_location = obj.position_model;
               
                % Save the trained models
                save('Location_model/Location_model.mat', 'trainedModel_location');
               

            end

            %########################## Train Floor Model ##########################
            if obj.Train_Floor

                % Initialize floor model if empty
                if isempty(obj.floor_model)
                    disp('=== Initializing Floor Model ===');
                    obj = obj.floor(); % This updates the object
                end
                
                % Verify model exists
                disp('=== Floor Model Status ===');
                disp(['Model exists: ', mat2str(~isempty(obj.floor_model))]);
                disp(['Model type: ', class(obj.floor_model)]);

               % Convert floor IDs to categorical (if they're numeric/strings)
               obj.floorID_y = categorical(obj.floorID_y);
        
               % Convert validation labels (critical fix)
               obj.floorID_valid_y = categorical(obj.floorID_valid_y);  

                % Train the model
                options = trainingOptions('adam', ...
                    'InitialLearnRate', 0.001,...
                    'L2Regularization', 1e-5, ...
                    'MaxEpochs', 40, ...
                    'MiniBatchSize', 66, ...
                    'ValidationData', {obj.normalize_valid_x, obj.floorID_valid_y}, ...
                    'ValidationPatience', 3, ...  % Early stopping equivalent in MATLAB
                    'Plots', 'training-progress', ...
                    'Verbose', false);
              
                % Prepare floor model for training
                obj.floor_model = trainNetwork(obj.normalize_x, obj.floorID_y, obj.floor_model, options);
                
               
                if ~exist('Floor_model', 'dir')
                    mkdir('Floor_model');
                end
                                
               
                % First extract the model to a temporary variable
                trainedModel_floor = obj.floor_model;
               
                % Save the trained models
                save('Floor_model/Floor_model.mat', 'trainedModel_floor');
            
            end

        end

        function [predict_floorID, predict_x, predict_y] = predict(obj, test_x)
            % Initialize outputs with proper dimensions
            n_samples = size(test_x, 1);
            predict_floorID = zeros(n_samples, 1);
            predict_x = zeros(n_samples, 1);
            predict_y = zeros(n_samples, 1);
            
            % Normalize input data
            test_x = obj.normalizeX(test_x);
            
            % Predict Location
            if obj.Run_Location
                % Don't reload model each time - use existing if available
                if isempty(obj.position_model)
                    loaded = load('Location_model/Location_model.mat');
                    obj.position_model = loaded.trainedModel_location;
                end
                
                % Ensure model is loaded
                if ~isempty(obj.position_model)
                    predict_Location = predict(obj.position_model, test_x);
                    [predict_x, predict_y] = obj.normY.reverse_normalizeY(...
                        predict_Location(:,1), predict_Location(:,2));
                else
                    warning('Position model not loaded');
                end
            end
            
            % Predict Floor
            if obj.Run_Floor
                % Don't reload model each time
                if isempty(obj.floor_model)
                    loaded = load('Floor_model/Floor_model.mat');
                    obj.floor_model = loaded.trainedModel_floor;
                end
                
                % Ensure model is loaded and is classification
                if ~isempty(obj.floor_model)
                    % Check if last layer is classificationLayer
                    if isa(obj.floor_model.Layers(end), 'nnet.cnn.layer.ClassificationOutputLayer')
                        [predict_floorID, ~] = classify(obj.floor_model, test_x);
                        predict_floorID = double(predict_floorID) - 1; % Convert to 0-based
                    else
                        % Handle regression output
                        floor_probs = predict(obj.floor_model, test_x);
                        [~, predict_floorID] = max(floor_probs, [], 2);
                        predict_floorID = predict_floorID - 1; % 0-based
                    end
                else
                    warning('Floor model not loaded');
                end
            end
        end
    
        function [floor_right, x_error, y_error, mean_error] = error(obj, test_x, test_y)
            % Get predictions
            [predict_floorID, predict_x, predict_y] = obj.predict(test_x);
            
            % Convert to column vectors
            predict_floorID = predict_floorID(:);
            predict_x = predict_x(:);
            predict_y = predict_y(:);
            true_x = test_y(:, 1);
            true_y = test_y(:, 2);
            floor_true = double(test_y(:, 3));
            
            % Debug output
            fprintf('\n=== Debug Info ===\n');
            fprintf('Samples: %d\n', size(test_x,1));
            fprintf('Floor predictions: %d\n', numel(predict_floorID));
            fprintf('Position predictions: %d\n', numel(predict_x));
            fprintf('First 3 floor predictions: '); disp(predict_floorID(1:5)');
            fprintf('First 3 true floors: '); disp(floor_true(1:5)');
            
            % Dimension validation
            if numel(predict_floorID) ~= size(test_x,1) || ...
               numel(predict_x) ~= size(test_x,1)
                error('Prediction dimension mismatch');
            end
            
            % Calculate metrics
            floor_right = sum(predict_floorID == floor_true);
            x_error = mean(abs(predict_x - true_x));
            y_error = mean(abs(predict_y - true_y));
            mean_error = mean(sqrt((predict_x - true_x).^2 + (predict_y - true_y).^2));
        end
    end

    methods (Access = private)
        function res = normalizeX(obj,arr, b)
            if nargin < 3
                b = exp(1);  % Default value for 'b' if not provided
            end
        
            % Call the normalizeX_powed function (already implemented)
            res = obj.normalizeX_powed(arr, b);
        
            % Calculate the total number of elements in the result
            num_elements = numel(res);
            
            % Check if the number of elements is divisible by 992
            % If it is, reshape the result into [-1, 992]
            if mod(num_elements, 992) == 0
                res = reshape(res, [], 992);  % Reshape into 992 columns
            else
                % If not divisible by 992, reshape into a 2D matrix based on the number of elements
                res = reshape(res, [], num_elements / size(res, 1));  % Reshape dynamically based on the data
            end
        end
        
        
        
        function res = normalizeX_powed(~,arr, b)
            % Initialize the result array with the same size as input
            res = double(arr);  % Ensure it is a float array
        
            % Get the size of the array
            [rows, cols] = size(res);
        
            % Iterate over each element of the array
            for i = 1:rows
                for j = 1:cols
                    if res(i,j) > 50 || isnan(res(i,j)) || res(i,j) < -95
                        % Replace values greater than 50, NaN, or less than -95 with 0
                        res(i,j) = 0;
                    elseif res(i,j) >= 0
                        % Set positive values to 1
                        res(i,j) = 1;
                    else
                        % Apply the transformation for negative values
                        res(i,j) = ((95 + res(i,j)) / 95.0) ^ b;
                    end
                end
            end
        end
        
        
        
        function res = normalizeX_zero_to_one(~,arr)
            % Initialize the result array with the same size as input
            res = double(arr);  % Ensure it is a float array
        
            % Get the size of the array
            [rows, cols] = size(res);
        
            % Iterate over each element of the array
            for i = 1:rows
                for j = 1:cols
                    if res(i,j) == 100 || isnan(res(i,j))
                        % Replace 100 or NaN with 0
                        res(i,j) = 0;
                    elseif res(i,j) < -100
                        % Replace values less than -100 with 0
                        res(i,j) = 0;
                    else
                        % Scale the value using the formula: 0.01 * (100 + value)
                        res(i,j) = 0.01 * (100 + res(i,j));
                    end
                end
            end
        end
        
        
        
        function res = normalizeX_powed_noise(~,arr, rate)
            % If rate is not provided, set it to 0 (default)
            if nargin < 2
                rate = 0;
            end
            
            % Initialize the result array with the same size as input
            res = double(arr);  % Ensure it is a float array
        
            % Get the size of the array
            [rows, cols] = size(res);
        
            % Iterate over each row
            for i = 1:rows
                % Generate random factor for noise scaling
                facter = (1 + rate / 2 - rand() * rate);
                
                % Iterate over each element in the row
                for j = 1:cols
                    if res(i,j) == 100 || isnan(res(i,j))
                        % Replace 100 or NaN with 0
                        res(i,j) = 0;
                    elseif res(i,j) < -100
                        % Replace values less than -100 with 0
                        res(i,j) = 0;
                    else
                        % Apply the scaling factor and ensure no value goes below -99
                        res(i,j) = res(i,j) * facter;
                        res(i,j) = max(res(i,j), -99);
                        
                        % Apply the normalization formula with exponentiation
                        res(i,j) = (0.01 * (100 + res(i,j))) ^ 2.71828;
                    end
                end
            end
        end

    end

    methods (Static)
        
        % Modify your oneHotEncode to handle multiple outputs:
        function encoded = oneHotEncode(arr, numOutputs)
            if nargin < 2
                numOutputs = 1;
            end
            
            % Base encoding
            arr = reshape(arr, [], 1);
            if ~iscategorical(arr)
                arr = categorical(arr);
            end
            onehot = onehotencode(arr, 2);
            
            % Replicate for multiple outputs
            encoded = cell(1, numOutputs);
            for i = 1:numOutputs
                encoded{i} = onehot;
            end
        end
        
        function decoded = oneHotDecode(arr)
            % Find the index of the maximum value in each row (axis=1)
            [~, decoded] = max(arr, [], 2);
        end
        
        function decoded_list = oneHotDecode_list(arrs)
            % Initialize an empty cell array to store the decoded results
            decoded_list = cell(1, length(arrs));
            
            % Loop through each array in the list and decode it
            for i = 1:length(arrs)
                decoded_list{i} = oneHotDecode(arrs{i});  % Call oneHotDecode function for each array
            end
        end

    end
end
      
