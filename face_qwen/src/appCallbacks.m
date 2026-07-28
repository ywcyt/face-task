% APPCALLBACKS 人脸识别系统GUI回调函数集合
%
% 所有回调函数通过guidata机制访问共享状态:
%   app = guidata(hObject);  % 获取当前状态
%   % ... 修改 app 字段 ...
%   guidata(hObject, app);   % 保存修改后的状态
%
% 状态结构体字段:
%   .dataset, .detector, .preprocessedTrain/Test, .pcaModel,
%   .svmModel, .ldaModel, .useLDA, .cam, .h, .demoSteps, .demoStep

function appCallbacks(h)
% APPCALLBACKS 绑定所有GUI回调函数
%
% 参数 h: createGUI() 返回的UI组件句柄结构体
    % 数据管理
    h.dm.btnImport.ButtonPushedFcn    = @cbImportDataset;
    h.dm.btnExport.ButtonPushedFcn    = @cbExportSplit;

    % 预处理
    h.pp.btnBatch.ButtonPushedFcn     = @cbBatchPreprocess;
    h.pp.btnSelectImg.ButtonPushedFcn = @cbBrowseDemoImage;
    h.pp.ddDemoImage.ValueChangedFcn = @cbSelectDemoImage;
    h.pp.btnNextStep.ButtonPushedFcn  = @cbNextStep;
    h.pp.btnPrevStep.ButtonPushedFcn  = @cbPrevStep;
    h.pp.btnResetStep.ButtonPushedFcn = @cbResetStep;

    % PCA特征提取
    h.pca.btnTrain.ButtonPushedFcn    = @cbTrainPCA;
    h.pca.btnProject.ButtonPushedFcn  = @cbPCAProject;
    h.pca.ddMode.ValueChangedFcn = @cbPCAModeChanged;

    % SVM分类识别
    h.svm.btnTrain.ButtonPushedFcn    = @cbTrainSVM;
    h.svm.btnCancel.ButtonPushedFcn   = @cbCancelSVM;
    h.svm.btnBatchTest.ButtonPushedFcn = @cbBatchTest;
    h.svm.btnSelectTest.ButtonPushedFcn = @cbSelectTestImage;
    h.svm.btnSave.ButtonPushedFcn     = @cbSaveModel;
    h.svm.btnLoad.ButtonPushedFcn     = @cbLoadModel;

    % 实时采集
    h.rt.btnOpenCam.ButtonPushedFcn   = @cbOpenCam;
    h.rt.btnCloseCam.ButtonPushedFcn  = @cbCloseCam;
    h.rt.btnCapture.ButtonPushedFcn   = @cbCapture;

    % 创新模块
    h.inn.btnTrainLDA.ButtonPushedFcn = @cbTrainLDA;
    h.inn.btnCompare.ButtonPushedFcn  = @cbCompareModes;
    h.inn.ddMode.ValueChangedFcn = @cbModeChanged;

    % 日志
    h.log.btnClearLog.ButtonPushedFcn = @cbClearLog;

    % 窗口关闭回调
    h.fig.CloseRequestFcn = @closeApp;
end

% ========== 辅助函数 ==========

function showImg(ax, img)
% SHOWIMG 在UIAxes上显示图像（自动适配）
    cla(ax);
    ax.Visible = 'off';
    imshow(img, 'Parent', ax);
end

function showGrayImg(ax, vec, imgSize)
% SHOWGRAYIMG 将列向量重塑为灰度图像并显示
    img = reshape(vec, imgSize);
    img = mat2gray(img);
    showImg(ax, img);
end

% ========== 数据管理回调 ==========

function cbImportDataset(hObject, ~)
% CBIMPORTDATASET 导入数据集按钮回调
    app = guidata(hObject);

    folderPath = uigetdir('', '选择人脸数据集文件夹');
    if folderPath == 0, return; end

    appLog(app, sprintf('正在导入数据集: %s', folderPath));
    app.h.dm.edtPath.Value = folderPath;

    try
        app.dataset = dataManager(folderPath);
    catch ME
        uialert(app.h.fig, sprintf('导入失败: %s', ME.message), '错误');
        appLog(app, sprintf('导入失败: %s', ME.message));
        return;
    end

    % 更新统计信息
    app.h.dm.lblTotal.Text = sprintf('总样本: %d', app.dataset.totalImages);
    app.h.dm.lblTrain.Text = sprintf('训练集: %d', size(app.dataset.trainIdx, 1));
    app.h.dm.lblTest.Text  = sprintf('测试集: %d', size(app.dataset.testIdx, 1));
    app.h.dm.lblPeople.Text = sprintf('人数: %d', app.dataset.numPeople);

    % 更新人员筛选下拉框
    personItems = [{'全部'}; app.dataset.classNames];
    app.h.dm.ddPerson.Items = personItems;
    app.h.dm.ddPerson.Value = '全部';

    % 更新分步演示图像下拉框
    allImageNames = {};
    for i = 1:size(app.dataset.trainIdx, 1)
        [~, name, ext] = fileparts(app.dataset.trainIdx{i, 1});
        allImageNames{end+1} = [name, ext];
    end
    app.h.pp.ddDemoImage.Items = allImageNames;

    % 更新PCA投影图像下拉框
    app.h.pca.ddProjImage.Items = allImageNames;

    % 启用后续操作按钮
    app.h.dm.btnExport.Enable = 'on';
    app.h.pp.btnBatch.Enable = 'on';
    app.h.dm.lblDmStatus.Text = '数据集导入成功';

    % 初始化人脸检测器（复用）
    app.detector = vision.CascadeObjectDetector('FrontalFaceCART', ...
        'MergeThreshold', 5, 'MinSize', [30, 30]);

    appLog(app, sprintf('数据集导入成功: %d人, %d张 (%d训练 / %d测试)', ...
        app.dataset.numPeople, app.dataset.totalImages, ...
        size(app.dataset.trainIdx, 1), size(app.dataset.testIdx, 1)));

    guidata(hObject, app);
end

function cbExportSplit(hObject, ~)
% CBEXPORTSPLIT 导出划分文件
    app = guidata(hObject);
    if isempty(app.dataset), return; end

    [filename, filepath] = uiputfile('*.mat', '保存划分文件');
    if filename == 0, return; end

    trainIdx = app.dataset.trainIdx;
    testIdx  = app.dataset.testIdx;
    save(fullfile(filepath, filename), 'trainIdx', 'testIdx');
    appLog(app, sprintf('划分文件已保存: %s', fullfile(filepath, filename)));
    guidata(hObject, app);
end

% ========== 预处理回调 ==========

function cbBatchPreprocess(hObject, ~)
% CBBATCHPREPROCESS 批量预处理全部训练集和测试集
    app = guidata(hObject);
    if isempty(app.dataset), return; end

    targetSize = [app.h.pp.numTargetSize.Value, app.h.pp.numTargetSize.Value];
    N_train = size(app.dataset.trainIdx, 1);
    N_test  = size(app.dataset.testIdx, 1);

    appLog(app, sprintf('开始批量预处理 (目标尺寸: %d×%d)...', targetSize(1), targetSize(2)));
    app.h.pp.progBatch.Visible = 'on';
    app.h.pp.btnBatch.Enable = 'off';

    % 预处理训练集
    preprocessedTrain = cell(N_train, 1);
    trainLabels = cell(N_train, 1);
    for i = 1:N_train
        try
            [img, ~] = facePreprocess(app.dataset.trainIdx{i, 1}, targetSize, app.detector);
            preprocessedTrain{i} = img;
            trainLabels{i} = app.dataset.trainIdx{i, 2};
        catch ME
            appLog(app, sprintf('警告: 训练图像 %d 预处理失败: %s', i, ME.message));
            % fallback: 直接灰度+缩放
            rawImg = imread(app.dataset.trainIdx{i, 1});
            if size(rawImg, 3) == 3, rawImg = rgb2gray(rawImg); end
            preprocessedTrain{i} = histeq(imresize(rawImg, targetSize));
            trainLabels{i} = app.dataset.trainIdx{i, 2};
        end

        app.h.pp.progFill.Position(3) = i / (N_train + N_test);
        app.h.pp.lblBatchStatus.Text = sprintf('训练集: %d/%d', i, N_train);
        drawnow limitrate;
    end

    % 预处理测试集
    preprocessedTest = cell(N_test, 1);
    testLabels = cell(N_test, 1);
    for i = 1:N_test
        try
            [img, ~] = facePreprocess(app.dataset.testIdx{i, 1}, targetSize, app.detector);
            preprocessedTest{i} = img;
            testLabels{i} = app.dataset.testIdx{i, 2};
        catch ME
            appLog(app, sprintf('警告: 测试图像 %d 预处理失败: %s', i, ME.message));
            rawImg = imread(app.dataset.testIdx{i, 1});
            if size(rawImg, 3) == 3, rawImg = rgb2gray(rawImg); end
            preprocessedTest{i} = histeq(imresize(rawImg, targetSize));
            testLabels{i} = app.dataset.testIdx{i, 2};
        end

        app.h.pp.progFill.Position(3) = (N_train + i) / (N_train + N_test);
        app.h.pp.lblBatchStatus.Text = sprintf('测试集: %d/%d', i, N_test);
        drawnow limitrate;
    end

    app.preprocessedTrain = preprocessedTrain;
    app.trainLabels = trainLabels;
    app.preprocessedTest = preprocessedTest;
    app.testLabels = testLabels;
    app.targetSize = targetSize;

    app.h.pp.progFill.Position(3) = 1;
    app.h.pp.lblBatchStatus.Text = sprintf('预处理完成 (%d训练 + %d测试)', N_train, N_test);
    app.h.pp.btnBatch.Enable = 'on';
    app.h.pca.btnTrain.Enable = 'on';

    appLog(app, sprintf('批量预处理完成: %d张训练 + %d张测试', N_train, N_test));
    guidata(hObject, app);
end

function cbSelectDemoImage(hObject, ~)
% CBSELECTDEMOIMAGE 选择分步演示图像
    app = guidata(hObject);
    selectedName = app.h.pp.ddDemoImage.Value;
    if isempty(selectedName), return; end

    % 查找对应的图像路径
    for i = 1:size(app.dataset.trainIdx, 1)
        [~, name, ext] = fileparts(app.dataset.trainIdx{i, 1});
        if strcmp([name, ext], selectedName)
            [~, app.demoSteps] = facePreprocess(app.dataset.trainIdx{i, 1}, ...
                app.targetSize, app.detector);
            app.demoStep = 0;
            showImg(app.h.pp.axBefore, app.demoSteps.original);
            cla(app.h.pp.axAfter);
            app.h.pp.lblStepName.Text = '步骤: 原始图像';
            app.h.pp.lblStepDesc.Text = '未经处理的原始图像';
            break;
        end
    end
    appLog(app, sprintf('分步演示: 已选择 %s', selectedName));
    guidata(hObject, app);
end

function cbBrowseDemoImage(hObject, ~)
% CBBROWSEDEMOIMAGE 浏览选择外部图像进行分步演示
    app = guidata(hObject);
    [filename, filepath] = uigetfile({'*.jpg;*.jpeg;*.png', '图像文件'}, '选择图像');
    if filename == 0, return; end

    imgPath = fullfile(filepath, filename);
    [~, app.demoSteps] = facePreprocess(imgPath, app.targetSize, app.detector);
    app.demoStep = 0;
    showImg(app.h.pp.axBefore, app.demoSteps.original);
    cla(app.h.pp.axAfter);
    app.h.pp.lblStepName.Text = '步骤: 原始图像';
    app.h.pp.lblStepDesc.Text = '未经处理的原始图像';
    appLog(app, sprintf('分步演示: 已选择外部图像 %s', filename));
    guidata(hObject, app);
end

function cbNextStep(hObject, ~)
% CBNEXTSTEP 分步演示：下一步
    app = guidata(hObject);
    if isempty(app.demoSteps), return; end

    stepNames  = {'人脸检测', '裁剪', '灰度变换', '尺寸归一化', '直方图均衡化', '人脸配准'};
    stepDescs  = {
        'Viola-Jones级联分类器定位人脸区域', ...
        '根据检测框裁剪人脸，排除背景干扰', ...
        'rgb2gray: 彩色→灰度，降低数据维度', ...
        'imresize: 统一缩放到目标尺寸', ...
        'histeq: 增强对比度，减少光照影响', ...
        '灰度投影法: 定位双眼位置，校正旋转角度'};
    stepFields = {'detected', 'cropped', 'gray', 'resized', 'equalized', 'aligned'};

    app.demoStep = min(app.demoStep + 1, 6);
    idx = app.demoStep;

    % 显示处理前/后对比
    if idx == 1
        showImg(app.h.pp.axBefore, app.demoSteps.original);
    else
        showImg(app.h.pp.axBefore, app.demoSteps.(stepFields{idx-1}));
    end
    showImg(app.h.pp.axAfter, app.demoSteps.(stepFields{idx}));

    app.h.pp.lblStepName.Text = sprintf('步骤 %d/6: %s', idx, stepNames{idx});
    app.h.pp.lblStepDesc.Text = stepDescs{idx};

    if app.demoSteps.detected_ok == false && idx == 1
        app.h.pp.lblStepDesc.Text = [stepDescs{idx}, ' (检测失败，使用原图)'];
    end
    guidata(hObject, app);
end

function cbPrevStep(hObject, ~)
% CBPREVSTEP 分步演示：上一步
    app = guidata(hObject);
    if isempty(app.demoSteps), return; end

    stepNames  = {'人脸检测', '裁剪', '灰度变换', '尺寸归一化', '直方图均衡化', '人脸配准'};
    stepFields = {'detected', 'cropped', 'gray', 'resized', 'equalized', 'aligned'};

    app.demoStep = max(app.demoStep - 1, 0);
    idx = app.demoStep;

    if idx == 0
        showImg(app.h.pp.axBefore, app.demoSteps.original);
        cla(app.h.pp.axAfter);
        app.h.pp.lblStepName.Text = '步骤: 原始图像';
        app.h.pp.lblStepDesc.Text = '未经处理的原始图像';
    else
        if idx == 1
            showImg(app.h.pp.axBefore, app.demoSteps.original);
        else
            showImg(app.h.pp.axBefore, app.demoSteps.(stepFields{idx-1}));
        end
        showImg(app.h.pp.axAfter, app.demoSteps.(stepFields{idx}));
        app.h.pp.lblStepName.Text = sprintf('步骤 %d/6: %s', idx, stepNames{idx});
    end
    guidata(hObject, app);
end

function cbResetStep(hObject, ~)
% CBRESETSTEP 分步演示：重置
    app = guidata(hObject);
    app.demoStep = 0;
    if ~isempty(app.demoSteps)
        showImg(app.h.pp.axBefore, app.demoSteps.original);
    end
    cla(app.h.pp.axAfter);
    app.h.pp.lblStepName.Text = '步骤: --';
    app.h.pp.lblStepDesc.Text = '';
    guidata(hObject, app);
end

% ========== PCA回调 ==========

function cbPCAModeChanged(hObject, ~)
% CBPCAMODECHANGED PCA配置模式切换回调
    app = guidata(hObject);
    mode = app.h.pca.ddMode.Value;
    if strcmp(mode, '主成分数量')
        app.h.pca.sldK.Enable = 'on';
        app.h.pca.sldVar.Enable = 'off';
    else
        app.h.pca.sldK.Enable = 'off';
        app.h.pca.sldVar.Enable = 'on';
    end
    guidata(hObject, app);
end

function cbTrainPCA(hObject, ~)
% CBTRAINPCA 训练PCA模型
    app = guidata(hObject);
    if isempty(app.preprocessedTrain), return; end

    % 读取PCA配置
    config = struct();
    if strcmp(app.h.pca.ddMode.Value, '主成分数量')
        config.mode = 'numComponents';
        config.k = round(app.h.pca.sldK.Value);
    else
        config.mode = 'varianceRatio';
        config.varThreshold = app.h.pca.sldVar.Value / 100;
    end

    appLog(app, sprintf('开始PCA训练 (模式: %s)...', app.h.pca.ddMode.Value));
    app.h.pca.progTrain.Visible = 'on';
    app.h.pca.progFill.Position(3) = 0.3;
    app.h.pca.btnTrain.Enable = 'off';
    drawnow;

    tStart = tic;
    try
        app.pcaModel = pcaTrain(app.preprocessedTrain, config);
    catch ME
        uialert(app.h.fig, sprintf('PCA训练失败: %s', ME.message), '错误');
        appLog(app, sprintf('PCA训练失败: %s', ME.message));
        app.h.pca.btnTrain.Enable = 'on';
        guidata(hObject, app);
        return;
    end
    pcaTime = toc(tStart);

    app.h.pca.progFill.Position(3) = 1;

    % ---- 显示平均脸 ----
    showGrayImg(app.h.pca.axMeanFace, app.pcaModel.meanFace, app.pcaModel.imgSize);

    % ---- 显示特征脸网格 ----
    displayEigenfaces(app.h.pca.axEigenfaces, app.pcaModel.W, ...
        app.pcaModel.imgSize, min(25, app.pcaModel.k));

    % ---- 显示方差贡献率曲线 ----
    plotVarianceCurve(app.h.pca.axVarCurve, app.pcaModel);

    app.h.pca.lblTrainStatus.Text = sprintf('PCA训练完成: 保留 %d 个主成分', app.pcaModel.k);
    app.h.pca.lblTrainTime.Text = sprintf('训练耗时: %.2f秒', pcaTime);
    app.h.pca.btnTrain.Enable = 'on';

    % 启用SVM训练和LDA训练
    app.h.svm.btnTrain.Enable = 'on';
    app.h.inn.btnTrainLDA.Enable = 'on';

    appLog(app, sprintf('PCA训练完成: k=%d, 累计方差=%.1f%%, 耗时=%.2f秒', ...
        app.pcaModel.k, app.pcaModel.cumVarRatio(end)*100, pcaTime));
    guidata(hObject, app);
end

function cbPCAProject(hObject, ~)
% CBPCAPROJECT 投影选定图像到PCA特征空间
    app = guidata(hObject);
    if isempty(app.pcaModel), return; end

    selectedName = app.h.pca.ddProjImage.Value;
    if isempty(selectedName), return; end

    % 查找图像索引
    imgIdx = 0;
    for i = 1:size(app.dataset.trainIdx, 1)
        [~, name, ext] = fileparts(app.dataset.trainIdx{i, 1});
        if strcmp([name, ext], selectedName)
            imgIdx = i;
            break;
        end
    end
    if imgIdx == 0, return; end

    % 执行PCA投影
    features = pcaProject(app.pcaModel, app.preprocessedTrain{imgIdx});

    % 显示投影系数（柱状图）
    cla(app.h.pca.axProjection);
    k = min(length(features), 50);  % 最多显示前50个系数
    bar(app.h.pca.axProjection, 1:k, features(1:k));
    title(app.h.pca.axProjection, sprintf('前%d个PCA系数', k));
    xlabel(app.h.pca.axProjection, '主成分索引');
    ylabel(app.h.pca.axProjection, '系数值');

    appLog(app, sprintf('PCA投影完成: %s (前5个系数: %s)', selectedName, ...
        num2str(features(1:min(5,end))', '%.2f ')));
    guidata(hObject, app);
end

% ========== SVM回调 ==========

function cbTrainSVM(hObject, ~)
% CBTRAINSVM 训练SVM多分类模型
    app = guidata(hObject);
    if isempty(app.pcaModel), return; end

    % 读取SVM配置
    config = struct();
    config.kernelFunction = app.h.svm.ddKernel.Value;
    config.boxConstraint  = app.h.svm.numC.Value;

    % 准备训练特征（PCA降维后的特征，转置为 N×k）
    trainFeatures = app.pcaModel.trainFeatures';  % N×k
    trainLabels = app.trainLabels;

    appLog(app, sprintf('开始训练SVM (核函数: %s, C=%.2f)...', ...
        config.kernelFunction, config.boxConstraint));
    app.h.svm.progTrain.Visible = 'on';
    app.h.svm.progFill.Position(3) = 0.1;
    app.h.svm.btnTrain.Enable = 'off';
    app.h.svm.btnCancel.Enable = 'on';
    drawnow;

    try
        app.svmModel = svmTrainPredict(trainFeatures, trainLabels, config);
    catch ME
        uialert(app.h.fig, sprintf('SVM训练失败: %s', ME.message), '错误');
        appLog(app, sprintf('SVM训练失败: %s', ME.message));
        app.h.svm.btnTrain.Enable = 'on';
        app.h.svm.btnCancel.Enable = 'off';
        guidata(hObject, app);
        return;
    end

    app.h.svm.progFill.Position(3) = 1;
    app.h.svm.lblTrainStatus.Text = sprintf( ...
        'SVM训练完成: %d类, %d个二分类器, 耗时%.1f秒', ...
        app.svmModel.numClasses, ...
        app.svmModel.numClasses*(app.svmModel.numClasses-1)/2, ...
        app.svmModel.trainTime);
    app.h.svm.btnTrain.Enable = 'on';
    app.h.svm.btnCancel.Enable = 'off';
    app.h.svm.btnBatchTest.Enable = 'on';

    appLog(app, sprintf('SVM训练完成: %d类, 耗时%.1f秒', ...
        app.svmModel.numClasses, app.svmModel.trainTime));
    guidata(hObject, app);
end

function cbCancelSVM(hObject, ~)
% CBCANCELSVM 取消SVM训练（注：MATLAB单线程，仅在训练间隙响应）
    app = guidata(hObject);
    appLog(app, 'SVM训练取消请求已发送（MATLAB单线程限制，训练可能仍会完成）');
    guidata(hObject, app);
end

function cbBatchTest(hObject, ~)
% CBBATCHTEST 批量测试集识别
    app = guidata(hObject);
    if isempty(app.svmModel), return; end

    appLog(app, '开始批量测试集识别...');
    app.h.svm.btnBatchTest.Enable = 'off';
    drawnow;

    % 获取测试集PCA特征
    testFeatures = zeros(size(app.preprocessedTest, 1), app.pcaModel.k);
    for i = 1:size(app.preprocessedTest, 1)
        feat = pcaProject(app.pcaModel, app.preprocessedTest{i});
        testFeatures(i, :) = feat';
    end

    % 如果使用LDA模式，需要LDA投影和LDA空间的SVM模型
    if app.useLDA && ~isempty(app.ldaModel) && ~isempty(app.ldaSvmModel)
        ldaTestFeatures = zeros(size(app.preprocessedTest, 1), app.ldaModel.nLDA);
        for i = 1:size(testFeatures, 1)
            ldaTestFeatures(i, :) = ldaProject(app.ldaModel, testFeatures(i, :)')';
        end
        results = svmBatchPredict(app.ldaSvmModel, ldaTestFeatures, app.testLabels);
    else
        results = svmBatchPredict(app.svmModel, testFeatures, app.testLabels);
    end

    % 显示精度
    app.h.svm.lblAccuracy.Text = sprintf('整体精度: %.1f%%  (%d/%d正确, 耗时%.1f秒)', ...
        results.accuracy * 100, sum(results.correct), length(results.correct), ...
        results.testTime);
    app.h.svm.lblAccuracy.FontColor = [0, 0.5, 0];

    % 显示混淆矩阵
    displayConfusionMatrix(app.h.svm.axConfusion, results.confusionMatrix, ...
        app.svmModel.classNames);

    app.h.svm.btnBatchTest.Enable = 'on';
    appLog(app, sprintf('批量测试完成: 精度=%.1f%%, 耗时=%.1f秒', ...
        results.accuracy * 100, results.testTime));

    % 保存测试结果
    app.batchResults = results;
    guidata(hObject, app);
end

function cbSelectTestImage(hObject, ~)
% CBSELECTTESTIMAGE 选择单张测试图像进行识别
    app = guidata(hObject);
    [filename, filepath] = uigetfile({'*.jpg;*.jpeg;*.png', '图像文件'}, '选择测试图像');
    if filename == 0, return; end

    imgPath = fullfile(filepath, filename);
    if isempty(app.pcaModel) || isempty(app.svmModel)
        uialert(app.h.fig, '请先完成PCA和SVM训练', '提示');
        return;
    end

    % 显示原始图像
    img = imread(imgPath);
    showImg(app.h.svm.axSingleImg, img);

    % 执行识别流水线（LDA模式使用ldaSvmModel）
    ldaModel = [];
    activeSvmModel = app.svmModel;
    if app.useLDA && ~isempty(app.ldaModel) && ~isempty(app.ldaSvmModel)
        ldaModel = app.ldaModel;
        activeSvmModel = app.ldaSvmModel;
    end

    result = recognizePipeline(imgPath, app.pcaModel, activeSvmModel, ...
        ldaModel, app.useLDA, struct('targetSize', app.targetSize), app.detector);

    % 显示结果
    app.h.svm.lblSingleResult.Text = sprintf('预测: %s', result.predLabel);
    if ~isnan(result.confidence)
        app.h.svm.lblConfidence.Text = sprintf('置信度: %.1f%%\n耗时: %.3f秒', ...
            result.confidence * 100, result.time);
    else
        app.h.svm.lblConfidence.Text = sprintf('耗时: %.3f秒', result.time);
    end

    appLog(app, sprintf('单张识别: %s → %s (置信度: %.1f%%, 耗时: %.3f秒)', ...
        filename, result.predLabel, result.confidence*100, result.time));
    guidata(hObject, app);
end

function cbSaveModel(hObject, ~)
% CBSAVEMODEL 保存训练好的模型
    app = guidata(hObject);
    [filename, filepath] = uiputfile('*.mat', '保存模型');
    if filename == 0, return; end

    pcaModel = app.pcaModel;
    svmModel = app.svmModel;
    ldaModel = app.ldaModel;
    ldaSvmModel = app.ldaSvmModel;
    useLDA = app.useLDA;
    save(fullfile(filepath, filename), 'pcaModel', 'svmModel', 'ldaModel', 'ldaSvmModel', 'useLDA');
    appLog(app, sprintf('模型已保存: %s', fullfile(filepath, filename)));
    guidata(hObject, app);
end

function cbLoadModel(hObject, ~)
% CBLOADMODEL 加载已保存的模型
    app = guidata(hObject);
    [filename, filepath] = uigetfile('*.mat', '加载模型');
    if filename == 0, return; end

    try
        data = load(fullfile(filepath, filename));
        if isfield(data, 'pcaModel'), app.pcaModel = data.pcaModel; end
        if isfield(data, 'svmModel'), app.svmModel = data.svmModel; end
        if isfield(data, 'ldaModel'), app.ldaModel = data.ldaModel; end
        if isfield(data, 'ldaSvmModel'), app.ldaSvmModel = data.ldaSvmModel; end
        if isfield(data, 'useLDA'), app.useLDA = data.useLDA; end

        % 更新界面状态
        app.h.svm.btnTrain.Enable = 'on';
        app.h.svm.btnBatchTest.Enable = 'on';
        app.h.svm.lblTrainStatus.Text = '模型已加载';

        if ~isempty(app.pcaModel)
            showGrayImg(app.h.pca.axMeanFace, app.pcaModel.meanFace, app.pcaModel.imgSize);
            displayEigenfaces(app.h.pca.axEigenfaces, app.pcaModel.W, ...
                app.pcaModel.imgSize, min(25, app.pcaModel.k));
            plotVarianceCurve(app.h.pca.axVarCurve, app.pcaModel);
        end

        appLog(app, sprintf('模型已加载: %s', fullfile(filepath, filename)));
    catch ME
        uialert(app.h.fig, sprintf('加载失败: %s', ME.message), '错误');
    end
    guidata(hObject, app);
end

% ========== 实时采集回调 ==========

function cbOpenCam(hObject, ~)
% CBOPENCAM 打开摄像头
    app = guidata(hObject);
    try
        app.cam = RealtimeCapture();
        app.cam.open(app.h.rt.axCamera);
        app.h.rt.btnOpenCam.Enable = 'off';
        app.h.rt.btnCloseCam.Enable = 'on';
        app.h.rt.btnCapture.Enable = 'on';
        appLog(app, '摄像头已打开');
    catch ME
        uialert(app.h.fig, sprintf('打开摄像头失败: %s', ME.message), '错误');
        appLog(app, sprintf('打开摄像头失败: %s', ME.message));
    end
    guidata(hObject, app);
end

function cbCloseCam(hObject, ~)
% CBCLOSECAM 关闭摄像头
    app = guidata(hObject);
    if ~isempty(app.cam)
        app.cam.close();
        app.cam = [];
    end
    app.h.rt.btnOpenCam.Enable = 'on';
    app.h.rt.btnCloseCam.Enable = 'off';
    app.h.rt.btnCapture.Enable = 'off';
    appLog(app, '摄像头已关闭');
    guidata(hObject, app);
end

function cbCapture(hObject, ~)
% CBCAPTURE 拍照识别
    app = guidata(hObject);
    if isempty(app.cam) || ~app.cam.isRunning
        uialert(app.h.fig, '请先打开摄像头', '提示');
        return;
    end
    if isempty(app.pcaModel) || isempty(app.svmModel)
        uialert(app.h.fig, '请先完成PCA和SVM训练', '提示');
        return;
    end

    app.h.rt.lblRtStatus.Text = '正在识别...';
    drawnow;

    try
        ldaModel = [];
        activeSvmModel = app.svmModel;
        if app.useLDA && ~isempty(app.ldaModel) && ~isempty(app.ldaSvmModel)
            ldaModel = app.ldaModel;
            activeSvmModel = app.ldaSvmModel;  % 使用LDA空间训练的SVM
        end
        result = app.cam.capture(app.pcaModel, activeSvmModel, ldaModel, app.useLDA);

        % 显示捕获的帧
        showImg(app.h.rt.axResultImg, result.capturedFrame);

        % 显示识别结果
        app.h.rt.lblResultName.Text = sprintf('姓名: %s', result.predLabel);
        if ~isnan(result.confidence)
            app.h.rt.lblResultConf.Text = sprintf('置信度: %.1f%%\n耗时: %.3f秒', ...
                result.confidence * 100, result.time);
        else
            app.h.rt.lblResultConf.Text = sprintf('耗时: %.3f秒', result.time);
        end

        % 显示预处理步骤缩略图
        displayPreprocessSteps(app.h.rt.axPreprocSteps, result.preprocessSteps);

        app.h.rt.lblRtStatus.Text = '识别完成';
        appLog(app, sprintf('实时识别: %s (置信度: %.1f%%, 耗时: %.3f秒)', ...
            result.predLabel, result.confidence*100, result.time));
    catch ME
        app.h.rt.lblRtStatus.Text = sprintf('识别失败: %s', ME.message);
        appLog(app, sprintf('实时识别失败: %s', ME.message));
    end
    guidata(hObject, app);
end

% ========== 创新模块回调 ==========

function cbTrainLDA(hObject, ~)
% CBTRAINLDA 训练LDA/Fisherfaces模型
    app = guidata(hObject);
    if isempty(app.pcaModel), return; end

    appLog(app, '开始训练LDA (Fisherfaces)...');
    app.h.inn.btnTrainLDA.Enable = 'off';
    drawnow;

    try
        pcaFeatures = app.pcaModel.trainFeatures;  % k×N
        app.ldaModel = ldaTrain(pcaFeatures, app.trainLabels, app.pcaModel);
    catch ME
        uialert(app.h.fig, sprintf('LDA训练失败: %s', ME.message), '错误');
        appLog(app, sprintf('LDA训练失败: %s', ME.message));
        app.h.inn.btnTrainLDA.Enable = 'on';
        guidata(hObject, app);
        return;
    end

    % 显示Fisherfaces
    displayEigenfaces(app.h.inn.axFisherfaces, app.ldaModel.fisherfaces, ...
        app.pcaModel.imgSize, min(25, app.ldaModel.nLDA));

    % 在LDA特征空间训练单独的SVM（解决维度不匹配问题）
    appLog(app, '正在训练LDA空间的SVM模型...');
    ldaTrainFeatures = app.ldaModel.trainFeatures';  % (C-1)×N → N×(C-1)
    svmConfig = struct('kernelFunction', app.h.svm.ddKernel.Value, ...
                       'boxConstraint', app.h.svm.numC.Value);
    app.ldaSvmModel = svmTrainPredict(ldaTrainFeatures, app.trainLabels, svmConfig);

    app.h.inn.lblLDAStatus.Text = sprintf('LDA训练完成: %d个判别方向 (LDA-SVM已就绪)', app.ldaModel.nLDA);
    app.h.inn.btnTrainLDA.Enable = 'on';
    app.h.inn.btnCompare.Enable = 'on';

    appLog(app, sprintf('LDA训练完成: %d个判别方向', app.ldaModel.nLDA));
    guidata(hObject, app);
end

function cbCompareModes(hObject, ~)
% CBCOMPAREMODES PCA vs PCA+LDA 精度对比
    app = guidata(hObject);
    if isempty(app.svmModel), return; end

    appLog(app, '开始精度对比测试 (PCA vs PCA+LDA)...');
    app.h.inn.btnCompare.Enable = 'off';
    drawnow;

    % 准备测试特征
    testFeaturesPCA = zeros(size(app.preprocessedTest, 1), app.pcaModel.k);
    for i = 1:size(app.preprocessedTest, 1)
        feat = pcaProject(app.pcaModel, app.preprocessedTest{i});
        testFeaturesPCA(i, :) = feat';
    end

    % PCA模式测试
    resultsPCA = svmBatchPredict(app.svmModel, testFeaturesPCA, app.testLabels);

    % PCA+LDA模式测试（复用cbTrainLDA中训练的ldaSvmModel）
    if ~isempty(app.ldaModel) && ~isempty(app.ldaSvmModel)
        testFeaturesLDA = zeros(size(app.preprocessedTest, 1), app.ldaModel.nLDA);
        for i = 1:size(testFeaturesPCA, 1)
            testFeaturesLDA(i, :) = ldaProject(app.ldaModel, testFeaturesPCA(i, :)')';
        end
        resultsLDA = svmBatchPredict(app.ldaSvmModel, testFeaturesLDA, app.testLabels);
        accLDA = resultsLDA.accuracy;
    else
        accLDA = NaN;
    end

    % 绘制对比柱状图
    cla(app.h.inn.axCompare);
    accPCA = resultsPCA.accuracy;
    if isnan(accLDA)
        bar(app.h.inn.axCompare, [accPCA*100]);
        app.h.inn.axCompare.XTickLabel = {'PCA+SVM'};
    else
        bar(app.h.inn.axCompare, [accPCA*100, accLDA*100]);
        app.h.inn.axCompare.XTickLabel = {'PCA+SVM', 'PCA+LDA+SVM'};
    end
    ylabel(app.h.inn.axCompare, '识别精度 (%)');
    title(app.h.inn.axCompare, '模式精度对比');
    ylim(app.h.inn.axCompare, [0, 100]);
    grid(app.h.inn.axCompare, 'on');

    % 在柱状图上标注数值
    if isnan(accLDA)
        text(app.h.inn.axCompare, 1, accPCA*100+2, sprintf('%.1f%%', accPCA*100), ...
            'HorizontalAlignment', 'center', 'FontWeight', 'bold');
    else
        text(app.h.inn.axCompare, 1, accPCA*100+2, sprintf('%.1f%%', accPCA*100), ...
            'HorizontalAlignment', 'center', 'FontWeight', 'bold');
        text(app.h.inn.axCompare, 2, accLDA*100+2, sprintf('%.1f%%', accLDA*100), ...
            'HorizontalAlignment', 'center', 'FontWeight', 'bold');
    end

    app.h.inn.btnCompare.Enable = 'on';
    appLog(app, sprintf('精度对比: PCA=%.1f%%, PCA+LDA=%.1f%%', ...
        accPCA*100, accLDA*100));
    guidata(hObject, app);
end

function cbModeChanged(hObject, ~)
% CBMODECHANGED 创新模块模式切换回调
    app = guidata(hObject);
    app.useLDA = strcmp(app.h.inn.ddMode.Value, 'PCA + LDA + SVM');
    if app.useLDA && isempty(app.ldaModel)
        uialert(app.h.fig, '请先训练LDA模型', '提示');
        app.h.inn.ddMode.Value = 'PCA + SVM';
        app.useLDA = false;
    end
    appLog(app, sprintf('切换模式: %s', app.h.inn.ddMode.Value));
    guidata(hObject, app);
end

% ========== 日志回调 ==========

function cbClearLog(hObject, ~)
% CBCLEARLOG 清空日志
    app = guidata(hObject);
    set(app.h.log.txtLog, 'String', {''});
    guidata(hObject, app);
end

% ========== 可视化辅助函数 ==========

function displayEigenfaces(ax, W, imgSize, numShow)
% DISPLAYEIGENFACES 显示特征脸/Fisherfaces网格
    cla(ax);
    ax.Visible = 'off';

    numShow = min(numShow, size(W, 2));
    nCols = ceil(sqrt(numShow));
    nRows = ceil(numShow / nCols);

    % 构建网格图像
    [h, w] = deal(imgSize(1), imgSize(2));
    montage_img = zeros(h * nRows, w * nCols);

    for i = 1:numShow
        row = floor((i-1) / nCols) + 1;
        col = mod(i-1, nCols) + 1;
        eigenface = reshape(W(:, i), imgSize);
        eigenface = mat2gray(eigenface);
        r1 = (row-1)*h + 1; r2 = row*h;
        c1 = (col-1)*w + 1; c2 = col*w;
        montage_img(r1:r2, c1:c2) = eigenface;
    end

    imshow(montage_img, 'Parent', ax);
    title(ax, sprintf('前%d个特征脸', numShow));
end

function plotVarianceCurve(ax, pcaModel)
% PLOTVARIANCECURVE 绘制方差贡献率曲线（双Y轴）
    cla(ax);

    allVarRatio = pcaModel.varRatio;
    allCumVar = pcaModel.cumVarRatio;
    k = length(allVarRatio);

    % 单条贡献率（左Y轴）
    yyaxis(ax, 'left');
    bar(ax, 1:k, allVarRatio * 100, 0.5);
    ylabel(ax, '单条贡献率 (%)');

    % 累计贡献率（右Y轴）
    yyaxis(ax, 'right');
    plot(ax, 1:k, allCumVar * 100, 'r-', 'LineWidth', 2);
    ylabel(ax, '累计贡献率 (%)');
    hold(ax, 'on');
    yline(ax, 95, 'r--', '95%阈值');
    hold(ax, 'off');

    xlabel(ax, '主成分索引');
    title(ax, sprintf('方差贡献率 (k=%d)', k));
    xlim(ax, [0, k+1]);
end

function displayConfusionMatrix(ax, cm, classNames)
% DISPLAYCONFUSIONMATRIX 显示混淆矩阵热力图
    cla(ax);

    % 归一化为百分比
    cmNorm = cm;
    for i = 1:size(cm, 1)
        rowSum = sum(cm(i, :));
        if rowSum > 0
            cmNorm(i, :) = cm(i, :) / rowSum * 100;
        end
    end

    imagesc(ax, cmNorm);
    colormap(ax, parula);
    colorbar(ax);
    title(ax, '混淆矩阵 (%)');
    xlabel(ax, '预测类别');
    ylabel(ax, '真实类别');

    % 如果类别太多（>15），简化标签
    if length(classNames) <= 15
        ax.XTick = 1:length(classNames);
        ax.YTick = 1:length(classNames);
        ax.XTickLabel = classNames;
        ax.YTickLabel = classNames;
        ax.XTickLabelRotation = 45;
    else
        ax.XTickLabelRotation = 45;
    end
end

function displayPreprocessSteps(ax, steps)
% DISPLAYPREPROCESSSTEPS 显示预处理最终结果（简化版缩略图展示）
    cla(ax);
    ax.Visible = 'off';

    % 显示配准后的最终图像
    if ~isempty(steps.aligned)
        imshow(steps.aligned, 'Parent', ax);
    end

    % 在标题中标注各步骤完成情况
    stepNames = {'检测', '裁剪', '灰度', '缩放', '均衡', '配准'};
    stepFields = {'detected_ok', 'cropped', 'gray', 'resized', 'equalized', 'aligned'};
    statusStr = '';
    for i = 1:length(stepNames)
        val = steps.(stepFields{i});
        if islogical(val)
            ok = val;
        else
            ok = ~isempty(val);
        end
        if ok
            statusStr = [statusStr, '✓', stepNames{i}, ' '];
        else
            statusStr = [statusStr, '✗', stepNames{i}, ' '];
        end
    end
    title(ax, statusStr, 'FontSize', 9);
end

function closeApp(hObject, ~)
% CLOSEAPP 应用关闭时的清理操作
    app = guidata(hObject);

    % 关闭摄像头
    if ~isempty(app.cam)
        try
            app.cam.close();
        catch
        end
        app.cam = [];
    end

    % 关闭图形窗口
    delete(hObject);
end
