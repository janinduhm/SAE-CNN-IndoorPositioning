function [T_x, T_y, V_x, V_y] = uniformSampling(all_train_data, all_train_labels, L, N)
    % Input validation
    if size(all_train_data, 1) ~= size(all_train_labels, 1)
        error('Data/labels mismatch');
    end
    
    coords = all_train_labels(:, 1:2);
    
    % 1. Remove buffer - use exact min/max to preserve all points
    min_coords = min(coords);
    max_coords = max(coords);
    
    % 2. Create grid that fully covers all points
    x_grid = min_coords(1):L:max_coords(1);
    y_grid = min_coords(2):L:max_coords(2);
    
    % Add end point if needed
    if x_grid(end) < max_coords(1)
        x_grid = [x_grid max_coords(1)];
    end
    if y_grid(end) < max_coords(2)
        y_grid = [y_grid max_coords(2)];
    end
    
    [X_grid, Y_grid] = meshgrid(x_grid, y_grid);
    grid_centers = [X_grid(:), Y_grid(:)];
    
    % Initialize with original data - we'll select from this
    remaining_idx = 1:size(all_train_data, 1);
    V_idx = [];
    
    % Process each grid cell
    for i = 1:size(grid_centers, 1)
        center = grid_centers(i, :);
        distances = vecnorm(coords(remaining_idx, :) - center, 2, 2);
        in_cell = distances <= (L/2);
        cell_idx = remaining_idx(in_cell);
        
        if ~isempty(cell_idx)
            % Randomize selection to avoid bias
            cell_idx = cell_idx(randperm(length(cell_idx)));
            
            % Take min(N, available) for validation
            n_select = min(N, length(cell_idx));
            V_idx = [V_idx; cell_idx(1:n_select)'];
            remaining_idx = setdiff(remaining_idx, cell_idx(1:n_select));
        end
    end
    
    % 3. Assign outputs - now ALL points are either in train or validation
    V_x = all_train_data(V_idx, :);
    V_y = all_train_labels(V_idx, :);
    T_x = all_train_data(remaining_idx, :);
    T_y = all_train_labels(remaining_idx, :);
    
    % Debug output
    fprintf('Original samples: %d\n', size(all_train_data,1));
    fprintf('Training samples: %d\n', size(T_x,1));
    fprintf('Validation samples: %d\n', size(V_x,1));
    fprintf('Coverage: %.1f%%\n', 100*(size(T_x,1)+size(V_x,1))/size(all_train_data,1));
end