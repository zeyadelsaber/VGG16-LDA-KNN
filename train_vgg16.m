%% 

clear;
clc;
close all;
rng(1);
%% Load datasets


paths = project_paths();
trainPath = paths.training;
valPath = paths.validation;
testPath = paths.test;



imdsTrain = imageDatastore(trainPath,...
    "IncludeSubfolders",true,...
    "LabelSource","foldernames");

imdsVal = imageDatastore(valPath,...
    "IncludeSubfolders",true,...
    "LabelSource","foldernames");

imdsTest = imageDatastore(testPath,...
    "IncludeSubfolders",true,...
    "LabelSource","foldernames");

% Display number of images per class

disp("Training set:");
countEachLabel(imdsTrain)

disp("Validation set:");
countEachLabel(imdsVal)

disp("Test set:");
countEachLabel(imdsTest)


%% Load the pretrained VGG16 network


net = vgg16;


inputSize = net.Layers(1).InputSize;


numClasses = numel(categories(imdsTrain.Labels));


%% Resize images for VGG16


augmenter = imageDataAugmenter( ...
    "RandRotation",[-10 10], ...
    "RandXTranslation",[-10 10], ...
    "RandYTranslation",[-10 10], ...
    "RandXReflection",true);

augTrain = augmentedImageDatastore(inputSize(1:2),imdsTrain, ...
    "DataAugmentation",augmenter);

augVal = augmentedImageDatastore(inputSize(1:2),imdsVal);

augTest = augmentedImageDatastore(inputSize(1:2),imdsTest);


%% Modify the pretrained network

lgraph = layerGraph(net);

newFC = fullyConnectedLayer(numClasses,...
    "Name","fc8",...
    "WeightLearnRateFactor",10,...
    "BiasLearnRateFactor",10);

newOutput = classificationLayer("Name","output");

lgraph = replaceLayer(lgraph,"fc8",newFC);
lgraph = replaceLayer(lgraph,"output",newOutput);

%analyzeNetwork(lgraph)


%% Define the training options

if canUseGPU
    execEnv = "gpu";
else
    execEnv = "cpu";
end

disp("Execution environment:");
disp(execEnv);
options = trainingOptions("adam",...
    "MaxEpochs",5,...
    "MiniBatchSize",16,...
    "InitialLearnRate",1e-4,...
    "ValidationData",augVal,...
    "ValidationFrequency",10,...
    "ValidationPatience", 5, ...
    "Shuffle","every-epoch",...
    "ExecutionEnvironment",execEnv,...
    "Plots","training-progress",...
    "Verbose",true);


%% Train the modified VGG16 network


trainedVGG16 = trainNetwork(augTrain,lgraph,options);


%% Test the trained model


YPredVGG16 = classify(trainedVGG16,augTest);

YTest = imdsTest.Labels;

accuracyVGG16 = mean(YPredVGG16 == YTest);
fprintf("VGG16 test accuracy: %.2f%%\n", accuracyVGG16 * 100);


%% Display the confusion matrix


figure
confusionchart(YTest,YPredVGG16 )

title("VGG16 Fine-Tuning Confusion Matrix")

exportgraphics(gcf, fullfile(paths.figures, "vgg16_confusion_matrix.png"));

%% save

save(fullfile(paths.models, "vgg16_result.mat"), ...
    "trainedVGG16", "accuracyVGG16", "YPredVGG16", "YTest");
