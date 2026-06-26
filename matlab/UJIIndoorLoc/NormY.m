classdef NormY
    properties
        long_max      % Scalar
        long_min      % Scalar
        lati_max      % Scalar
        lati_min      % Scalar
        long_scale    % Scalar
        lati_scale    % Scalar
    end
    
    methods
        function obj = fit(obj, long, lati)
            % Convert to double and ensure column vectors
            long = double(long(:));
            lati = double(lati(:));
            
            % Compute parameters
            obj.long_max = max(long);
            obj.long_min = min(long);
            obj.long_scale = obj.long_max - obj.long_min;
            
            obj.lati_max = max(lati);
            obj.lati_min = min(lati);
            obj.lati_scale = obj.lati_max - obj.lati_min;
        end
        
        function [long, lati] = normalizeY(obj, longitude_arr, latitude_arr)
            % Check initialization
            if isempty(obj.long_min)
                error('Normalization parameters not initialized. Call fit() first.');
            end
            
            % Convert to double and ensure column vectors
            longitude_arr = double(longitude_arr(:));
            latitude_arr = double(latitude_arr(:));
            
            % Perform normalization with explicit scalar expansion
            long = (longitude_arr - double(obj.long_min)) / double(obj.long_scale);
            lati = (latitude_arr - double(obj.lati_min)) / double(obj.lati_scale);
        end
        
        function [long, lati] = reverse_normalizeY(obj, longitude_arr, latitude_arr)
            % Check initialization
            if isempty(obj.long_min)
                error('Normalization parameters not initialized. Call fit() first.');
            end
            
            % Convert to double and ensure column vectors
            longitude_arr = double(longitude_arr(:));
            latitude_arr = double(latitude_arr(:));
            
            % Reverse normalization
            long = (longitude_arr * double(obj.long_scale)) + double(obj.long_min);
            lati = (latitude_arr * double(obj.lati_scale)) + double(obj.lati_min);
        end
    end
end