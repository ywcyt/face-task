function pca_face_recognition_gui()
%PCA_FACE_RECOGNITION_GUI  Interactive GUI for PCA face recognition.

state = struct();
state.model = [];
state.datasetPath = fullfile(pwd, 'face_final');
state.faceSize = [56, 46];
state.trainCountPerClass = 8;
state.energyThreshold = 0.90;
state.useFaceDetection = true;
state.stepByStep = false;
state.autoCloseFigures = true;
state.currentClassIndex = 1;
state.statusText = 'Ready.';

fig = uifigure('Name', 'PCA Face Recognition GUI', 'Position', [100 100 1280 760]);
fig.Color = [0.96 0.96 0.98];
fig.CloseRequestFcn = @onClose;

main = uigridlayout(fig, [1 2]);
main.ColumnWidth = {340, '1x'};
main.RowHeight = {'1x'};
main.Padding = [14 14 14 14];
main.ColumnSpacing = 12;
main.RowSpacing = 12;

left = uipanel(main, 'Title', 'Controls');
left.BackgroundColor = [0.98 0.98 0.99];
left.FontWeight = 'bold';
left.Layout.Row = 1;
left.Layout.Column = 1;

right = uipanel(main, 'Title', 'Results');
right.BackgroundColor = [1 1 1];
right.FontWeight = 'bold';
right.Layout.Row = 1;
right.Layout.Column = 2;

leftGrid = uigridlayout(left, [16 2]);
leftGrid.RowHeight = {22, 30, 22, 30, 22, 30, 22, 30, 22, 30, 22, 30, 22, 30, '1x', 36};
leftGrid.ColumnWidth = {'1x', '1x'};
leftGrid.Padding = [12 12 12 12];
leftGrid.RowSpacing = 8;
leftGrid.ColumnSpacing = 8;

tmpLabel = uilabel(leftGrid, 'Text', 'Dataset folder', 'FontWeight', 'bold');
tmpLabel.Layout.Row = 1;
tmpLabel.Layout.Column = [1 2];
state.datasetField = uieditfield(leftGrid, 'text', 'Value', state.datasetPath, 'Editable', 'off');
state.datasetField.Layout.Row = 2;
state.datasetField.Layout.Column = [1 2];
state.chooseButton = uibutton(leftGrid, 'Text', 'Choose Folder', 'ButtonPushedFcn', @onChooseDataset);
state.chooseButton.Layout.Row = 3;
state.chooseButton.Layout.Column = [1 2];

tmpLabel = uilabel(leftGrid, 'Text', 'Face size', 'FontWeight', 'bold');
tmpLabel.Layout.Row = 4;
tmpLabel.Layout.Column = [1 2];
state.faceSizeField = uieditfield(leftGrid, 'text', 'Value', '56,46');
state.faceSizeField.Layout.Row = 5;
state.faceSizeField.Layout.Column = [1 2];

tmpLabel = uilabel(leftGrid, 'Text', 'Train per class', 'FontWeight', 'bold');
tmpLabel.Layout.Row = 6;
tmpLabel.Layout.Column = [1 2];
state.trainCountField = uieditfield(leftGrid, 'numeric', 'Value', state.trainCountPerClass, 'Limits', [1 Inf], 'RoundFractionalValues', 'on');
state.trainCountField.Layout.Row = 7;
state.trainCountField.Layout.Column = [1 2];

tmpLabel = uilabel(leftGrid, 'Text', 'Energy threshold', 'FontWeight', 'bold');
tmpLabel.Layout.Row = 8;
tmpLabel.Layout.Column = [1 2];
state.energyField = uieditfield(leftGrid, 'numeric', 'Value', state.energyThreshold, 'Limits', [0.1 0.999], 'LowerLimitInclusive', 'on', 'UpperLimitInclusive', 'on');
state.energyField.Layout.Row = 9;
state.energyField.Layout.Column = [1 2];

tmpLabel = uilabel(leftGrid, 'Text', 'Detection', 'FontWeight', 'bold');
tmpLabel.Layout.Row = 10;
tmpLabel.Layout.Column = [1 2];
state.detectDrop = uidropdown(leftGrid, 'Items', {'On', 'Off'}, 'Value', 'On');
state.detectDrop.Layout.Row = 11;
state.detectDrop.Layout.Column = [1 2];

tmpLabel = uilabel(leftGrid, 'Text', 'Mode', 'FontWeight', 'bold');
tmpLabel.Layout.Row = 12;
tmpLabel.Layout.Column = [1 2];
state.modeDrop = uidropdown(leftGrid, 'Items', {'Summary', 'Manual report'}, 'Value', 'Manual report');
state.modeDrop.Layout.Row = 13;
state.modeDrop.Layout.Column = [1 2];

state.runButton = uibutton(leftGrid, 'Text', 'Run PCA', 'ButtonPushedFcn', @onRun);
state.runButton.Layout.Row = 14;
state.runButton.Layout.Column = [1 2];
state.runButton.FontWeight = 'bold';
state.runButton.BackgroundColor = [0.22 0.43 0.72];
state.runButton.FontColor = [1 1 1];

state.statusLabel = uilabel(leftGrid, 'Text', state.statusText, 'FontAngle', 'italic');
state.statusLabel.Layout.Row = 15;
state.statusLabel.Layout.Column = [1 2];
state.progress = [];

rightGrid = uigridlayout(right, [2 2]);
rightGrid.RowHeight = {'1x', 220};
rightGrid.ColumnWidth = {'1x', '1x'};
rightGrid.Padding = [12 12 12 12];
rightGrid.RowSpacing = 10;
rightGrid.ColumnSpacing = 10;

state.axMean = uiaxes(rightGrid);
state.axMean.Layout.Row = 1;
state.axMean.Layout.Column = 1;
state.axMean.Title.String = 'Mean Face';
state.axMean.XTick = [];
state.axMean.YTick = [];

state.axEigen = uiaxes(rightGrid);
state.axEigen.Layout.Row = 1;
state.axEigen.Layout.Column = 2;
state.axEigen.Title.String = 'Top Eigenfaces';
state.axEigen.XTick = [];
state.axEigen.YTick = [];

state.logBox = uitextarea(rightGrid, 'Editable', 'off', 'FontName', 'Consolas');
state.logBox.Layout.Row = 2;
state.logBox.Layout.Column = 1;
state.logBox.Value = {'GUI ready.'};

state.table = uitable(rightGrid);
state.table.Layout.Row = 2;
state.table.Layout.Column = 2;
state.table.ColumnName = {'Person', 'TrainCount', 'TestCount', 'Accuracy', 'Selected'};
state.table.Data = cell(0, 5);

fig.UserData = state;
updateStatus('Ready. Choose a folder and click Run PCA.');

    function onChooseDataset(~, ~)
        current = fig.UserData;
        folder = uigetdir(current.datasetPath, 'Select face dataset folder');
        if isequal(folder, 0)
            return;
        end
        current.datasetPath = folder;
        current.datasetField.Value = folder;
        fig.UserData = current;
        appendLog(['Dataset selected: ' folder]);
        updateStatus('Dataset updated.');
    end

    function onRun(~, ~)
        current = fig.UserData;
        current.datasetPath = current.datasetField.Value;
        current.faceSize = parseFaceSize(current.faceSizeField.Value);
        current.trainCountPerClass = max(1, round(current.trainCountField.Value));
        current.energyThreshold = current.energyField.Value;
        current.useFaceDetection = strcmp(current.detectDrop.Value, 'On');
        current.stepByStep = strcmp(current.modeDrop.Value, 'Manual report');
        fig.UserData = current;

        drawnow;

        appendLog('Starting PCA run...');
        updateStatus('Running training and recognition...');

        try
            model = pca_face_recognition_course(current.datasetPath, current.faceSize, current.trainCountPerClass, current.energyThreshold, current.useFaceDetection, false, false);
            current.model = model;
            fig.UserData = current;
            refreshOutputs(current.model);
            updateStatus(sprintf('Done. Accuracy: %.2f%%', current.model.testAccuracy * 100));
            appendLog(sprintf('Finished. Accuracy = %.2f%%', current.model.testAccuracy * 100));
        catch ME
            appendLog(['ERROR: ' ME.message]);
            updateStatus('Failed. See log for details.');
        end

    end

    function refreshOutputs(model)
        if isempty(model)
            return;
        end
        try
            meanImg = reshape(model.meanFace, model.faceSize);
            imshow(meanImg, [], 'Parent', state.axMean);
            state.axMean.Title.String = 'Mean Face';
            state.axMean.Visible = 'off';
        catch
        end

        try
            nShow = min(6, size(model.eigenfaces, 2));
            if nShow >= 1
                tileRows = 2;
                tileCols = 3;
                canvas = zeros(model.faceSize(1) * tileRows, model.faceSize(2) * tileCols);
                for i = 1:nShow
                    rowIdx = floor((i - 1) / tileCols);
                    colIdx = mod(i - 1, tileCols);
                    r1 = rowIdx * model.faceSize(1) + 1;
                    r2 = r1 + model.faceSize(1) - 1;
                    c1 = colIdx * model.faceSize(2) + 1;
                    c2 = c1 + model.faceSize(2) - 1;
                    canvas(r1:r2, c1:c2) = reshape(model.eigenfaces(:, i), model.faceSize);
                end
                imshow(canvas, [], 'Parent', state.axEigen);
                state.axEigen.Title.String = 'Top Eigenfaces (1-6)';
                state.axEigen.Visible = 'off';
            end
        catch
        end

        rows = cell(numel(model.classNames), 5);
        for i = 1:numel(model.classNames)
            rows{i,1} = model.classNames{i};
            rows{i,2} = sum(model.trainLabels == i);
            rows{i,3} = sum(model.testLabels == i);
            if isempty(model.testLabels)
                rows{i,4} = 'N/A';
            else
                idx = model.testLabels == i;
                if any(idx)
                    rows{i,4} = sprintf('%.2f%%', mean(model.predictedLabels(idx) == model.testLabels(idx)) * 100);
                else
                    rows{i,4} = 'N/A';
                end
            end
            rows{i,5} = '';
        end
        state.table.Data = rows;
        if ~isempty(model.predictedLabels) && ~isempty(model.testLabels)
            for i = 1:numel(model.classNames)
                if any(model.testLabels == i)
                    state.table.Data{i,5} = sprintf('%d', sum(model.predictedLabels == i));
                end
            end
        end

        summaryLines = {
            sprintf('Classes: %d', numel(model.classNames));
            sprintf('Train images: %d', numel(model.trainLabels));
            sprintf('Test images: %d', numel(model.testLabels));
            sprintf('Components: %d', model.selectedComponents);
            sprintf('Accuracy: %.2f%%', model.testAccuracy * 100)
        };
        appendLog([{ 'Summary:' }; summaryLines]);
    end

    function updateStatus(msg)
        current = fig.UserData;
        current.statusText = msg;
        current.statusLabel.Text = msg;
        fig.UserData = current;
        drawnow;
    end

    function appendLog(msg)
        if isempty(msg)
            return;
        end
        current = fig.UserData;
        lines = current.logBox.Value;
        if ischar(msg) || isstring(msg)
            msg = splitlines(string(msg));
            msg = cellstr(msg);
        end
        lines = [lines; msg(:)]; %#ok<AGROW>
        if numel(lines) > 400
            lines = lines(end-399:end);
        end
        current.logBox.Value = lines;
        fig.UserData = current;
        drawnow;
    end

    function faceSize = parseFaceSize(textValue)
        parts = regexp(textValue, '[,xX ]+', 'split');
        parts = parts(~cellfun('isempty', parts));
        if numel(parts) ~= 2
            error('Face size must be like 56,46');
        end
        faceSize = [str2double(parts{1}), str2double(parts{2})];
        if any(isnan(faceSize)) || any(faceSize <= 0)
            error('Face size must contain positive numbers.');
        end
        faceSize = round(faceSize);
    end

    function onClose(~, ~)
        try
            delete(state.progress);
        catch
        end
        delete(fig);
    end
end