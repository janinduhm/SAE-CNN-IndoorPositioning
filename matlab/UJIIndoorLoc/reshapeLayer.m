classdef reshapeLayer < nnet.layer.Layer ...
     & nnet.layer.Formattable
    % Custom reshape layer to reshape input for Conv1D
    
    methods
        function layer = reshapeLayer(name)
            % Constructor
            layer.Name = name;
            layer.Description = "Reshape input to 3D for Conv1D layer";
        end

        function Z = predict(layer, X)
            % X is of size [features x batch], reshape to [features x 1 x batch]
            % X is of size [features x batch]
            features = size(X, 1);
            batchSize = size(X, 2);

            % Reshape to [features x 1 x batch]
            Z = reshape(X, [features, 1, batchSize]);

            Z = dlarray(Z,'SCB');
            
            disp(size(X))  % Check dimensions before reshaping
                disp(size(Z))  % Check dimensions after reshaping
        end
    end
end
