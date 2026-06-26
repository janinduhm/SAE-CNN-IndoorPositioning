
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%tainingData visualization
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Load the CSV data
trainingData = readtable('trainingData.csv');  % Fixed typo in variable name

% Convert table to array if needed
dataArraytr = table2array(trainingData);

% Extract coordinates
x = dataArraytr(:, 993);  % Height/Z coordinate
y = dataArraytr(:, 994);  % X coordinate
z = dataArraytr(:, 995);  % Y coordinate

% If you have building/floor IDs, extract them (adjust column numbers as needed)
% buildingID = dataArraytr(:, [appropriate column]); 
% floorID = dataArraytr(:, [appropriate column]);

%% 2D Plot
figure;
scatter(x, y, 10, 'filled');  % Basic scatter plot since no grouping variable
xlabel('X (m)');
ylabel('Y (m)');
title('Tampere "trainingData" 2D View');
grid on;
axis equal;  % For proper scaling

%% 3D Plot
figure;

% First, convert continuous z-values to discrete floor IDs
% Assuming each floor has a fixed height (e.g., 3m per floor)
floor_height = 3; % Adjust this based on your building's floor height
floorIDs = round(z / floor_height); % Convert heights to floor numbers

% Create a colormap with distinct colors for each floor
unique_floors = unique(floorIDs);
colors = lines(length(unique_floors)); % or use another colormap like 'parula', 'hsv'

% Plot each floor separately for proper legend
hold on;
for i = 1:length(unique_floors)
    idx = (floorIDs == unique_floors(i));
    scatter3(x(idx), y(idx), z(idx), 10, colors(i,:), 'filled');
end

xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');
title('Tampere "trainingData" 3D View');
grid on;

% Create legend
legend_strings = arrayfun(@(f) sprintf('Floor %d', f), unique_floors, 'UniformOutput', false);
lgd1 = legend(legend_strings, 'Location', 'best');
title(lgd1,'Floor ID')

% Set viewing angle
view(30, 20);  % azimuth=30°, elevation=10°
hold off;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%testData visualization
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Load the CSV data
testData = readtable('testData.csv');  % Fixed typo in variable name

% Convert table to array if needed
dataArrayts = table2array(testData);

% Extract coordinates
x = dataArrayts(:, 993);  % Height/Z coordinate
y = dataArrayts(:, 994);  % X coordinate
z = dataArrayts(:, 995);  % Y coordinate

% If you have building/floor IDs, extract them (adjust column numbers as needed)
% buildingID = dataArraytr(:, [appropriate column]); 
% floorID = dataArraytr(:, [appropriate column]);

%% 2D Plot
figure;
scatter(x, y, 10, 'filled');  % Basic scatter plot since no grouping variable
xlabel('X (m)');
ylabel('Y (m)');
title('Tampere "testData" 2D View');
grid on;
axis equal;  % For proper scaling

%% 3D Plot
figure;

% First, convert continuous z-values to discrete floor IDs
% Assuming each floor has a fixed height (e.g., 3m per floor)
floor_height = 3; % Adjust this based on your building's floor height
floorIDs = round(z / floor_height); % Convert heights to floor numbers

% Create a colormap with distinct colors for each floor
unique_floors = unique(floorIDs);
colors = lines(length(unique_floors)); % or use another colormap like 'parula', 'hsv'

% Plot each floor separately for proper legend
hold on;
for i = 1:length(unique_floors)
    idx = (floorIDs == unique_floors(i));
    scatter3(x(idx), y(idx), z(idx), 10, colors(i,:), 'filled');
end

xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');
title('Tampere "testData" 3D View');
grid on;

% Create legend
legend_strings = arrayfun(@(f) sprintf('Floor %d', f), unique_floors, 'UniformOutput', false);
lgd2 = legend(legend_strings, 'Location', 'best');
title(lgd2,'Floor ID')

% Set viewing angle
view(30, 20);  % azimuth=30°, elevation=10°
hold off;
