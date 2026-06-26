classdef norm_X
    properties
        model % Store the model
    end
    
    methods
        function obj = norm_X()
            % Constructor method (initialize model to empty)
            obj.model = [];
        end
        
        function obj = fit(obj, arr)
            % Fit method to calculate the robust scaler and store the model
            res = double(arr); % Convert to double for consistent float handling

            % Replace 100 and NaN with 0
            res(res == 100 | isnan(res)) = 0;

            % Use MATLAB's robust scaling (scaled by median and IQR)
            obj.model = robustScaler(res);

        end
        
        function res = transform(obj, arr)
            % Transform method to apply the scaling based on the fitted model
            if isempty(obj.model)
                % If no model is fitted, fit the model first
                obj = fit(obj, arr);
            end

            % Replace 100 and NaN with 0 in the input array
            res = double(arr);
            res(res == 100 | isnan(res)) = 0;
            
            % Apply the scaling transformation using the fitted model
            res = obj.model.transform(res);
        end
    end
end

% Define the robustScaler function
function model = robustScaler(data)
    % This is a simplified version of robust scaling based on median and IQR
    % Compute median and IQR for scaling
    med = median(data, 1);
    iqr = iqr(data, 1);
    
    % Create the model structure
    model.median = med;
    model.iqr = iqr;
    
    % Define the transform function as part of the model
    model.transform = @(x) (x - med) ./ iqr; % Apply the scaling
    
end
