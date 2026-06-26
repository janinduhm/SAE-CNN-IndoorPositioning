classdef EncoderDNN < handle
    properties
        normY
        input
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
        
        longitude_normalize_y
        latitude_normalize_y
    
        floorID_y
        floorID_valid_y
     
        buildingID_y
        buildingID_valid_y
        
        position_base_model
        % position_predict_output
        
        predict_Building
 
        longitude_normalize_valid_y
        latitude_normalize_valid_y
        
        Run_Floor
        Run_Location
        Run_Building
        layers_POS  % <-- This will store the layer graph
        % Metrics tracking properties
        training_acc = [];    % To store training accuracy
        validation_acc = [];   % To store validation accuracy
        training_rmse = [];   % To store training RMSE
        validation_rmse = [];  % To store validation RMSE
        epoch_list = []; 
    end

    methods
        % Constructor
         
        function obj = EncoderDNN()
            % Initialize the normY
            obj.normY = NormY();
            
            % Initialize input layer (520 dimensions)
            obj.input = featureInputLayer(520, 'Name', 'input');
            
            % Encoder layers
            encoderLayers = [
                obj.input
                fullyConnectedLayer(128, 'Name', 'encoder_layer1')
                reluLayer('Name', 'encoder_layer1_activation_ReLU')
                fullyConnectedLayer(64, 'Name', 'encoder_layer2')
                reluLayer('Name', 'encoder_layer2_activation_ReLU')
            ];
            
            % Decoder layers
            decoderLayers = [
                fullyConnectedLayer(128, 'Name', 'decoder_layer2')
                reluLayer('Name', 'decoder_layer2_activation_ReLU')
                fullyConnectedLayer(520, 'Name', 'decoder_layer1')
                reluLayer('Name', 'decoder_layer1_activation_ReLU')

            ];
            
            % Create full autoencoder (input -> decoded output)
            obj.encoder_model_128_64 = [encoderLayers; decoderLayers; regressionLayer('Name', 'output')];
            analyzeNetwork(obj.encoder_model_128_64);
            % Create encoder model (input -> bottleneck)
            encoderNet = layerGraph(encoderLayers);
            obj.bottleneck_model_128_64 = dlnetwork(encoderNet);
            analyzeNetwork(obj.bottleneck_model_128_64);

        end
        

        % Preprocessing
                
        function obj = floor(obj)

                % Define model parameters
                obj.AE_floor_bottleneck = '128_64';
                obj.floor_layers = '99-22,66-22,33-22';
            
                obj.floor_base_model = obj.bottleneck_model_128_64();

                % Create layer graph
                lgraph = layerGraph(obj.floor_base_model);
                
                reshapeLayerObj = reshapeLayer('floor_reshape_layer');
                dropoutLayerObj = dropoutLayer(0.7, 'Name', 'floor_dropout_layer'); % Paper uses 0.7

                % reshapeLayer = reshapeLayer([outputSize(1), 1], 'Name', 'position_reshape');
                lgraph  = addLayers( lgraph , reshapeLayerObj);
                lgraph = addLayers(lgraph, dropoutLayerObj);

                lgraph  = connectLayers(lgraph , obj.floor_base_model.Layers(end).Name, 'floor_reshape_layer');
                lgraph = connectLayers(lgraph, 'floor_reshape_layer', 'floor_dropout_layer');


                % Branch 1: Kernel size 22
                floor_branch = [                    
                    convolution1dLayer(22, 99, 'Name', 'floor_convolution_layer1', 'Padding', 'same', 'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
                    eluLayer('Name', 'floor_convolution_layer1_activation_ELU')  % Activation after conv1
                    convolution1dLayer(22, 66, 'Name', 'floor_convolution_layer2', 'Padding', 'same', 'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
                    eluLayer('Name', 'floor_convolution_layer2_activation_ELU')  % Activation after conv2
                    convolution1dLayer(22, 33, 'Name', 'floor_convolution_layer3', 'Padding', 'same', 'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
                    eluLayer('Name', 'floor_convolution_layer3_activation_ELU')  % Activation after conv3
                    flattenLayer('Name', 'floor_flatten_layer')
                    fullyConnectedLayer(15, 'Name', 'floor_fullyconnected_layer', 'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
                    softmaxLayer('Name', 'floor_output_layer_activation_Softmax')
                    classificationLayer('Name', 'floor_output_classification_layer')

                ];

                % Add branches to layer graph
                lgraph = addLayers(lgraph, floor_branch);
              
                % Connect dropout to convolution branches
                obj.floor_model = connectLayers(lgraph, 'floor_dropout_layer', 'floor_convolution_layer1');

                analyzeNetwork(obj.floor_model);
        end

        function obj = pos(obj)
                
                % Define model parameters
                obj.floor_layers = '99-22,66-22,33-22';
         
                obj.position_base_model = obj.bottleneck_model_128_64();

                % Create layer graph
                lgraph  = layerGraph(obj.position_base_model);
             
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

                ];
                
                % Add branch to layer graph
                 lgraph  = addLayers( lgraph , position_branch);
                
                % Connect branch to reshape layer
                 obj.position_model = connectLayers(lgraph, 'position_dropout', 'position_conv1_22');
                 analyzeNetwork(obj.position_model);       
        end

        function obj = building(obj)
            % Define model parameters
            obj.AE_building_bottleneck = '256_128';
            
                obj.building_base_model = obj.bottleneck_model_128_64(); % You'll need to define this function
                
                % Create layer graph
                lgraph = layerGraph(obj.building_base_model);
                
                % Add dropout layer
                dropoutLayerObj = dropoutLayer(0.7, 'Name', 'building_dropout_layer');
                lgraph = addLayers(lgraph, dropoutLayerObj);
                % Add building classification head
                building_branch = [
                    fullyConnectedLayer(64, 'Name', 'building_fullyconnected_layer1')  % SAE bottleneck output → 64
                    reluLayer('Name', 'building_fullyconnected_layer1_activation_ReLU') % Add ReLU activation
                    fullyConnectedLayer(3, 'Name', 'building_fullyconnected_layer2')    % Directly map to 3 classes
                    softmaxLayer('Name', 'building_output_layer_activation_Softmax')
                    classificationLayer('Name', 'building_output_classification_layer')
                ];                    
                
                % Add head to layer graph
                lgraph = addLayers(lgraph, building_branch);
                
                % Connect head to base model
                lgraph = connectLayers(lgraph, obj.building_base_model.Layers(end).Name, 'building_dropout_layer');
                obj.building_model = connectLayers(lgraph, 'building_dropout_layer', 'building_fullyconnected_layer1');


                analyzeNetwork(obj.building_model);

        end
        
        function obj = preprocess(obj, train_x, train_y, valid_x, valid_y)
            % Initialize NormY if not already done
            if isempty(obj.normY) || isempty(obj.normY.long_min)
                obj.normY = NormY();
                obj.normY = obj.normY.fit(train_y(:, 1), train_y(:, 2));
            end
          
            
            % Normalize input data
            obj.normalize_x = obj.normalizeX(train_x);
            obj.normalize_valid_x = obj.normalizeX(valid_x);

            % Normalize longitude (1st column) and latitude (2nd column)
            obj.normY.fit(train_y(:, 1), train_y(:, 2));  
            [obj.longitude_normalize_y, obj.latitude_normalize_y] = obj.normY.normalizeY(train_y(:, 1), train_y(:, 2));
           
            % Floor (3rd column) and Building IDs (4th column)
            obj.floorID_y = train_y(:, 3);   % 
            obj.buildingID_y = train_y(:, 4); % 
        
            % Repeat for validation data
            [obj.longitude_normalize_valid_y, obj.latitude_normalize_valid_y] = ...
                obj.normY.normalizeY(valid_y(:, 1), valid_y(:, 2));
            obj.floorID_valid_y = valid_y(:, 3);
            obj.buildingID_valid_y = valid_y(:, 4);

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


                obj.position = [obj.longitude_normalize_y, obj.latitude_normalize_y];
                obj.position_valid = [obj.longitude_normalize_valid_y, obj.latitude_normalize_valid_y];
                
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

                % One-hot encode labels for all three outputs
                y_train = obj.create_combined_categories(obj.buildingID_y, obj.floorID_y);
                y_valid = obj.create_combined_categories(obj.buildingID_valid_y, obj.floorID_valid_y);
        

                % Train the model
                options = trainingOptions('adam', ...
                    'InitialLearnRate', 0.001,...
                    'L2Regularization', 1e-5, ...
                    'MaxEpochs', 40, ...
                    'MiniBatchSize', 66, ...
                    'ValidationData', {obj.normalize_valid_x, y_valid}, ...
                    'ValidationPatience', 3, ...  % Early stopping equivalent in MATLAB
                    'Plots', 'training-progress', ...
                    'Verbose', false, ...
                    'OutputFcn', @(info)obj.storeMetrics(info));  % <-- ADD THIS


                % Prepare floor model for training
                obj.floor_model = trainNetwork(obj.normalize_x, y_train, obj.floor_model, options);
                
              % Plot the accuracy after training
                obj.plotTrainingMetrics(1); % floor model

                if ~exist('Floor_model', 'dir')
                    mkdir('Floor_model');
                end
                                
               
                % First extract the model to a temporary variable
                trainedModel_floor = obj.floor_model;
               
                % Save the trained models
                save('Floor_model/Floor_model.mat', 'trainedModel_floor');
            
            end

            %########################## Train Building Model ##########################
            if obj.Train_Building
                
                 % Initialize building model if empty
                if isempty(obj.building_model)
                    disp('=== Initializing Building Model ===');
                    obj = obj.building(); % This updates the object
                end
                
                % Verify model exists
                disp('=== Building Model Status ===');
                disp(['Model exists: ', mat2str(~isempty(obj.building_model))]);
                disp(['Model type: ', class(obj.building_model)]);

                % Convert building IDs to categorical
                obj.buildingID_y = categorical(obj.buildingID_y);
                obj.buildingID_valid_y = categorical(obj.buildingID_valid_y); 


                 % Train the model
                options = trainingOptions('adam', ...
                    'InitialLearnRate', 0.001,...
                    'L2Regularization', 1e-5, ...
                    'MaxEpochs', 40, ...
                    'MiniBatchSize', 66, ...
                    'ValidationData', {obj.normalize_valid_x, obj.buildingID_valid_y}, ...
                    'ValidationPatience', 3, ...  % Early stopping equivalent in MATLAB
                    'Plots', 'training-progress', ...
                    'Verbose', false, ...
                    'OutputFcn', @(info)obj.storeMetrics(info));  % <-- ADD THIS
                
                % Prepare building model for training
                obj.building_model = trainNetwork(obj.normalize_x, obj.buildingID_y, obj.building_model, options);

                % Plot the accuracy after training
                obj.plotTrainingMetrics(1); % building model
                
                if ~exist('Building_model', 'dir')
                    mkdir('Building_model');
                end
                 
                % First extract the model to a temporary variable
                trainedModel_building = obj.building_model;
               
                % Save the trained models
                save('Building_model/Building_model.mat', 'trainedModel_building');

            end
       end

 function stop = storeMetrics(obj, info)
            stop = false;
        
            persistent training_acc validation_acc
        
            if isempty(training_acc)
                training_acc = [];
                validation_acc = [];
            end
        
            % Append training accuracy or NaN
            if isfield(info, 'TrainingAccuracy') && ~isempty(info.TrainingAccuracy)
                training_acc(end+1) = info.TrainingAccuracy;
            else
                training_acc(end+1) = NaN;
            end
        
            % Append validation accuracy or NaN
            if isfield(info, 'ValidationAccuracy') && ~isempty(info.ValidationAccuracy)
                validation_acc(end+1) = info.ValidationAccuracy;
            else
                validation_acc(end+1) = NaN;
            end
        
            % Only print if info.Epoch is a positive integer
            if isfield(info, 'Epoch') && ~isempty(info.Epoch) && info.Epoch > 0 && floor(info.Epoch) == info.Epoch
                % Also check training_acc and validation_acc arrays are not empty
                if ~isempty(training_acc) && ~isempty(validation_acc)
                    fprintf('Epoch %d - Train Acc: %.2f%% | Val Acc: %.2f%%\n', ...
                        info.Epoch, training_acc(end), validation_acc(end));
                end
            end
        
            % Save metrics back to obj when training is done
            if isfield(info, 'State') && strcmp(info.State, 'done')
                obj.training_acc = training_acc;
                obj.validation_acc = validation_acc;
                training_acc = [];
                validation_acc = [];
            end
        end
        
        
      function plotTrainingMetrics(obj, fig_id)
    disp('Training Accuracies:');
    disp(obj.training_acc);
    disp('Validation Accuracies:');
    disp(obj.validation_acc);

    if isempty(obj.training_acc) || all(isnan(obj.training_acc))
        warning('No training accuracy data available to plot.');
        return;
    end

    figure(fig_id);
    clf;
    hold on;

    iterations_per_epoch = 277;
    total_iterations = length(obj.training_acc);
    epoch_numbers = (1:total_iterations) / iterations_per_epoch;

    % Scale accuracies from percent to [0, 1]
    train_acc_scaled = obj.training_acc / 100;
    val_acc_scaled = obj.validation_acc / 100;

    % Smoothing
    window_size = 8;
    smooth_train = movmean(train_acc_scaled, window_size, 'omitnan');

    % Plot training accuracy
    validTrain = ~isnan(train_acc_scaled);
    plot(epoch_numbers(validTrain), train_acc_scaled(validTrain), 'r:', 'LineWidth', 1, 'DisplayName', 'Training');
    plot(epoch_numbers(validTrain), smooth_train(validTrain), 'r-', 'LineWidth', 2, 'DisplayName', 'Training (smoothed)');

    % Plot validation accuracy
    if ~isempty(val_acc_scaled) && ~all(isnan(val_acc_scaled))
        validVal = ~isnan(val_acc_scaled);
        val_epoch_numbers = (1:length(val_acc_scaled)) / iterations_per_epoch;
        plot(val_epoch_numbers(validVal), val_acc_scaled(validVal), 'b--', 'LineWidth', 2, 'DisplayName', 'Validation');
    end

    xlabel('Epoch');
    ylabel('Accuracy');
    legend('Location', 'best');
    grid on;
    ylim([0 1]);

    max_epoch = max(epoch_numbers);
    xticks(0:ceil(max_epoch));
    xlim([0 max_epoch]);

    drawnow;

    timestamp = datestr(now, 'yyyymmdd_HHMMSS');
    print(gcf, sprintf('128-64_%s.eps', timestamp), '-depsc', '-r300', '-vector');
end



         % Predict Location
       function [predict_buildingID, predict_floorID, predict_longitude, predict_latitude] = predict(obj, test_x)
            % Initialize prediction output variables
            predict_buildingID = [];
            predict_floorID = [];
            predict_longitude = [];
            predict_latitude = [];
            
            % Normalize the input data (x)
            test_x = obj.normalizeX(test_x);  % Assuming normalize is defined elsewhere or is a built-in MATLAB function
            
            % ################## Predict Location ##################
            if obj.Run_Location
                % Load the pre-trained position model
                obj.position_model = load('Location_model/Location_model.mat');
                
                obj.position_model = obj.position_model.trainedModel_location;

                % Predict longitude and latitude
                predict_Location = predict(obj.position_model, test_x);
                [predict_longitude, predict_latitude] = obj.normY.reverse_normalizeY(predict_Location(:, 1), predict_Location(:, 2));
            end

            % ################## Predict Floor ##################
            if obj.Run_Floor
                % Load the pre-trained floor model
                obj.floor_model = load('Floor_model/Floor_model.mat');
                
                obj.floor_model = obj.floor_model.trainedModel_floor;
               
                % Predict floor ID
                floor_probs = predict(obj.floor_model, test_x);
                % predict_floorID = predict_floorID(1,:) + predict_floorID(2,:) + predict_floorID(3,:);
                % predict_floorID = obj.oneHotDecode(predict_floorID);

                % Get the class with highest probability (1-based index)
                [~, predict_floorID] = max(floor_probs, [], 2);
                
                % Convert to 0-based index if needed
                predict_floorID = predict_floorID - 1;


            end

            % ################## Predict Building ##################
            if obj.Run_Building
                % Load the pre-trained building model
                obj.building_model = load('Building_model/building_model.mat');
                
                obj.building_model = obj.building_model.trainedModel_building;

                % Predict building ID
                building_probs = predict(obj.building_model, test_x);
                % predict_buildingID = obj.oneHotDecode(predict_buildingID);

                % Get the class with highest probability (1-based index)
                [~, predict_buildingID] = max(building_probs, [], 2);
                
                % Convert to 0-based index if needed
                predict_buildingID = predict_buildingID - 1;


            end
        end

        % Calculate error metrics
        function [building_right, floor_right, longitude_error, latitude_error, mean_error] = error(obj, test_x, test_y)
            % Get predictions
            [predict_buildingID, predict_floorID, predict_longitude, predict_latitude] = obj.predict(test_x);
        
            % Round building/floor predictions in case they're float
            building_pred = round(predict_buildingID);
            floor_pred = round(predict_floorID);
        

            % Extract true values
            true_long = test_y(:, 1)';
            true_lati = test_y(:, 2)';
            % floor_true = test_y(:, 3)';
            % building_true = test_y(:, 4)';
            
            floor_true = double(test_y(:, 3));
            building_true = double(test_y(:, 4));
    
            % Convert predicted floor IDs (1-15) back to building/floor pairs
            predicted_floor = mod(predict_floorID, 5);        % 0-4

            fprintf('Model Status:\n');
            fprintf('Position Model: %s\n', mat2str(~isempty(obj.position_model)));
            fprintf('Floor Model: %s\n', mat2str(~isempty(obj.floor_model)));
            fprintf('Building Model: %s\n', mat2str(~isempty(obj.building_model)));

            floor_pred = floor_pred(:);
            floor_true = floor_true(:);
            building_pred = building_pred(:);
            building_true = building_true(:);

            % Accuracy
            building_right = sum(building_pred == building_true);
            floor_right    = sum(predicted_floor == floor_true);
        

            disp("Adjusted floor_pred:");
            disp(predicted_floor(1:min(10, end))');
            % 
            disp("True floor labels:");
            disp(floor_true(1:min(10, end))');


            % Error metrics
            longitude_error = mean(sqrt((predict_longitude(:)' - true_long).^2));
            latitude_error  = mean(sqrt((predict_latitude(:)' - true_lati).^2));
            mean_error      = mean(sqrt((predict_longitude(:)' - true_long).^2 + (predict_latitude(:)' - true_lati).^2));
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
            
            % Check if the number of elements is divisible by 520
            % If it is, reshape the result into [-1, 520]
            if mod(num_elements, 520) == 0
                res = reshape(res, [], 520);  % Reshape into 520 columns
            else
                % If not divisible by 520, reshape into a 2D matrix based on the number of elements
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

    methods (Access = private)
       function y_categorical = create_combined_categories(obj,buildingIDs, floorIDs)
           
            % Create combined labels (e.g., "B1F3" for Building 1 Floor 3)
            combined_labels = compose('B%dF%d', buildingIDs, floorIDs);
            
            % Define all 15 possible categories in order
            all_categories = arrayfun(@(b) arrayfun(@(f) sprintf('B%dF%d', b, f), ...
                               0:4, 'UniformOutput', false), 0:2, 'UniformOutput', false);

            all_categories = unique([all_categories{:}]);
            
            % Convert to categorical with all possible categories
            y_categorical = categorical(combined_labels, all_categories);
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
      
