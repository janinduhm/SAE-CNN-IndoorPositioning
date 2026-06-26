
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%tainingData visualization
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Load the CSV data
tainingData = readtable('trainingData.csv');

% Convert table to array if needed
dataArraytr = table2array(tainingData);

% Extract labels and coordinates
buildingID = dataArraytr(:, 524);
floor = dataArraytr(:, 523);
longitude = dataArraytr(:, 521);
latitude = dataArraytr(:, 522);

% 2D Plot
figure;
gscatter(longitude, latitude, buildingID, [], '.', 8);
xlabel('Longitude (m)');
ylabel('Latitude (m)');
title('UJIIndoorLoc "trainingData" 2D View');
lgd1 = legend('Building 0', 'Building 1', 'Building 2');
title(lgd1,'Building ID')
grid on;

% 3D Plot
figure;
% Create a colormap for the buildings
colors = lines(max(buildingID)+1); % Create enough distinct colors
scatter3(longitude, latitude, floor, 10, colors(buildingID+1,:), 'filled');
xlabel('Longitude (m)');
ylabel('Latitude (m)');
zlabel('Floor ID');
title('UJIIndoorLoc "trainingData" 3D View');

% Create legend manually
hold on;
h = zeros(max(buildingID)+1, 1);
for i = 0:max(buildingID)
    h(i+1) = plot3(NaN, NaN, NaN, 'o', 'Color', colors(i+1,:), 'MarkerFaceColor', colors(i+1,:));
end
lgd2 = legend(h, strcat('Building ', string(0:max(buildingID))));
title(lgd2,'Building ID')
hold off;
grid on;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%validationData visualization
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Load the CSV data
validationData = readtable('validationData.csv');

% Convert table to array if needed
dataArrayval = table2array(validationData);

% Extract labels and coordinates
buildingID = dataArrayval(:, 524);
floor = dataArrayval(:, 523);
longitude = dataArrayval(:, 521);
latitude = dataArrayval(:, 522);

% 2D Plot
figure;
gscatter(longitude, latitude, buildingID, [], '.', 8);
xlabel('Longitude (m)');
ylabel('Latitude (m)');
title('UJIIndoorLoc "validationData" 2D View');
lgd3 = legend('Building 0', 'Building 1', 'Building 2');
title(lgd3,'Building ID')
grid on;

% 3D Plot
figure;
% Create a colormap for the buildings
colors = lines(max(buildingID)+1); % Create enough distinct colors
scatter3(longitude, latitude, floor, 10, colors(buildingID+1,:), 'filled');
xlabel('Longitude (m)');
ylabel('Latitude (m)');
zlabel('Floor ID');
title('UJIIndoorLoc "validationData" 3D View');

% Create legend manually
hold on;
h = zeros(max(buildingID)+1, 1);
for i = 0:max(buildingID)
    h(i+1) = plot3(NaN, NaN, NaN, 'o', 'Color', colors(i+1,:), 'MarkerFaceColor', colors(i+1,:));
end
lgd4 = legend(h, strcat('Building ', string(0:max(buildingID))));
title(lgd4,'Building ID')
hold off;
grid on;