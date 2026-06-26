function [train_x, train_y, valid_x, valid_y, test_x, test_y] = loadData(train_csv_path, test_csv_path)
    % LOADDATA Loads and preprocesses training and test data
    % Outputs:
    %   train_x: Training features [n_samples × 520]
    %   train_y: Training labels [n_samples × 4] (lon, lat, floor, building)
    %   valid_x: Validation features [m_samples × 520]
    %   valid_y: Validation labels [m_samples × 4]
    %   test_x: Test features [k_samples × 520]
    %   test_y: Test labels [k_samples × 4]

  
    % Check if files exist
    if ~isfile('trainingData.csv') || ~isfile('validationData.csv')
        error('Data files not found. Ensure trainingData.csv and validationData.csv exist in the current folder');
    end

    % Load training data with error handling
    try
        all_train_data = table2array(train_csv_path(:, 1:520));
        all_train_labels = table2array(train_csv_path(:, 521:524));
        
        % Validate training data
        if isempty(all_train_data) || isempty(all_train_labels)
            error('Training data is empty');
        end
        if size(all_train_data, 2) ~= 520 || size(all_train_labels, 2) ~= 4
            error('Training data dimensions incorrect. Expected 520 features and 4 labels');
        end
    catch ME
        error('Failed to load training data: %s', ME.message);
    end

    % Load test data with error handling
    try
        test_x = table2array(test_csv_path(:, 1:520));
        test_y = table2array(test_csv_path(:, 521:524));
        
        % Validate test data
        if isempty(test_x) || isempty(test_y)
            error('Test data is empty');
        end
        if size(test_x, 2) ~= 520 || size(test_y, 2) ~= 4
            error('Test data dimensions incorrect. Expected 520 features and 4 labels');
        end
    catch ME
        error('Failed to load test data: %s', ME.message);
    end

    % Set uniform sampling parameters
    L = 3;  % Cell grid side length in meters
    N = 5;  % Number of validation samples per cell

    % Apply uniform sampling with additional checks
    try
        % Verify coordinates are valid before sampling
        coords = all_train_labels(:, 1:2);
        if any(isnan(coords(:))) || any(isinf(coords(:)))
            error('Training labels contain invalid coordinates (NaN or Inf)');
        end
        
        [train_x, train_y, valid_x, valid_y] = uniformSampling(all_train_data, all_train_labels, L, N);
        
        % Verify sampling produced non-empty sets
        if isempty(train_x) || isempty(valid_x)
            error('Uniform sampling produced empty training or validation sets. Try adjusting L or N.');
        end
    catch ME
        error('Data sampling failed: %s', ME.message);
    end
    
    % Final output validation
    if size(train_x, 1) ~= size(train_y, 1) || size(valid_x, 1) ~= size(valid_y, 1)
        error('Mismatched feature/label counts after sampling');
    end
    
    fprintf('Data loaded successfully:\n');
    fprintf('Training samples: %d\nValidation samples: %d\nTest samples: %d\n',...
            size(train_x,1), size(valid_x,1), size(test_x,1));
end