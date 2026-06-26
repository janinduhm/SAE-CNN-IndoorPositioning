classdef NormY
    properties
        x_max      % Scalar
        x_min      % Scalar
        y_max      % Scalar
        y_min      % Scalar
        x_scale    % Scalar
        y_scale    % Scalar
    end
    
    methods
        function obj = fit(obj, x, y)
            % Convert to double and ensure column vectors
            x = double(x(:));
            y = double(y(:));
            
            % Compute parameters
            obj.x_max = max(x);
            obj.x_min = min(x);
            obj.x_scale = obj.x_max - obj.x_min;
            
            obj.y_max = max(y);
            obj.y_min = min(y);
            obj.y_scale = obj.y_max - obj.y_min;
        end
        
        function [x, y] = normalizeY(obj, x_arr, y_arr)
            % Check initialization
            if isempty(obj.x_min)
                error('Normalization parameters not initialized. Call fit() first.');
            end
            
            % Convert to double and ensure column vectors
            x_arr = double(x_arr(:));
            y_arr = double(y_arr(:));
            
            % Perform normalization with explicit scalar expansion
            x = (x_arr - double(obj.x_min)) / double(obj.x_scale);
            y = (y_arr - double(obj.y_min)) / double(obj.y_scale);
        end
        
        function [x, y] = reverse_normalizeY(obj, x_arr, y_arr)
            % Check initialization
            if isempty(obj.x_min)
                error('Normalization parameters not initialized. Call fit() first.');
            end
            
            % Convert to double and ensure column vectors
            x_arr = double(x_arr(:));
            y_arr = double(y_arr(:));
            
            % Reverse normalization
            x = (x_arr * double(obj.x_scale)) + double(obj.x_min);
            y = (y_arr * double(obj.y_scale)) + double(obj.y_min);
        end
    end
end