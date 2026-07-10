
%%

clear;
clc;
close all;
rng(1);

%% Load saved VGG16 result
paths = project_paths();
load(fullfile(paths.models, "vgg16_result.mat"), "trainedVGG16");

%% 3. Load datasets
trainPath = paths.training;
valPath = paths.validation;
testPath = paths.test;


imdsTrain = imageDatastore(trainPath, ...
    "IncludeSubfolders",true, ...
    "LabelSource","foldernames");

imdsVal = imageDatastore(valPath, ...
    "IncludeSubfolders",true, ...
    "LabelSource","foldernames");

imdsTest = imageDatastore(testPath, ...
    "IncludeSubfolders",true, ...
    "LabelSource","foldernames");

%% Resize images for VGG16
inputSize = trainedVGG16.Layers(1).InputSize;

augTrain = augmentedImageDatastore(inputSize(1:2),imdsTrain);
augVal   = augmentedImageDatastore(inputSize(1:2),imdsVal);
augTest  = augmentedImageDatastore(inputSize(1:2),imdsTest);

%%  Extract deep features from fc7
% fc7 gives a 4096-dimensional high-level feature vector.
featuresTrain = activations(trainedVGG16,augTrain,"fc7","OutputAs","rows");
featuresVal   = activations(trainedVGG16,augVal,"fc7","OutputAs","rows");
featuresTest  = activations(trainedVGG16,augTest,"fc7","OutputAs","rows");

YTrain = imdsTrain.Labels;
YVal   = imdsVal.Labels;
YTest  = imdsTest.Labels;

%% 6. Feature selection using MRMR
% MRMR ranks features by high relevance and low redundancy.


featureNumbers = [25 50 100 200 300 500 750 1000 1500 2000];
kValues = 1:2:15;

idx = fscmrmr(featuresTrain,YTrain);

%% Tune LDA
bestValAccLDA = 0;

for n = featureNumbers
    selectedTrain = featuresTrain(:,idx(1:n));
    selectedVal   = featuresVal(:,idx(1:n));

    ldaModel = fitcdiscr(selectedTrain,YTrain);
    YValPred = predict(ldaModel,selectedVal);

    valAcc = mean(YValPred == YVal);

    if valAcc > bestValAccLDA
        bestValAccLDA = valAcc;
        bestNumFeaturesLDA = n;
    end
end

%% Final LDA test
selectedTrain = featuresTrain(:,idx(1:bestNumFeaturesLDA));
selectedTest  = featuresTest(:,idx(1:bestNumFeaturesLDA));

ldaModel = fitcdiscr(selectedTrain,YTrain);
YPred_LDA = predict(ldaModel,selectedTest);

accuracy_LDA = mean(YPred_LDA == YTest);

figure;
confusionchart(YTest,YPred_LDA);
title("VGG16 Deep Features + MRMR + LDA");
exportgraphics(gcf, fullfile(paths.figures, "vgg16_mrmr_lda_confusion_matrix.png"));

%% Tune KNN
bestValAccKNN = 0;

for n = featureNumbers
    selectedTrain = featuresTrain(:,idx(1:n));
    selectedVal   = featuresVal(:,idx(1:n));

    for k = kValues
        knnModel = fitcknn(selectedTrain,YTrain, ...
            "NumNeighbors",k, ...
            "Standardize",true);

        YValPred = predict(knnModel,selectedVal);
        valAcc = mean(YValPred == YVal);

        if valAcc > bestValAccKNN
            bestValAccKNN = valAcc;
            bestNumFeaturesKNN = n;
            bestK = k;
        end
    end
end

%% Final KNN test
selectedTrain = featuresTrain(:,idx(1:bestNumFeaturesKNN));
selectedTest  = featuresTest(:,idx(1:bestNumFeaturesKNN));

knnModel = fitcknn(selectedTrain,YTrain, ...
    "NumNeighbors",bestK, ...
    "Standardize",true);

YPred_KNN = predict(knnModel,selectedTest);

accuracy_KNN = mean(YPred_KNN == YTest);

figure;
confusionchart(YTest,YPred_KNN);
title("VGG16 Deep Features + MRMR + KNN");
exportgraphics(gcf, fullfile(paths.figures, "vgg16_mrmr_knn_confusion_matrix.png"));

%% 9. Save results
save(fullfile(paths.models, "vgg16_features_result.mat"), ...
    "featuresTrain","featuresVal","featuresTest", ...
    "idx", ...
    "bestNumFeaturesLDA", ...
    "bestNumFeaturesKNN", ...
    "bestValAccLDA", ...
    "bestValAccKNN", ...
    "bestK", ...
    "accuracy_LDA", ...
    "accuracy_KNN", ...
    "ldaModel", ...
    "knnModel", ...
    "YPred_LDA", ...
    "YPred_KNN", ...
    "YTest");


%% best parameters
fprintf("\n========== Best Parameters ==========\n");

fprintf("Best LDA Features : %d\n", bestNumFeaturesLDA);

fprintf("Best KNN Features : %d\n", bestNumFeaturesKNN);

fprintf("Best K : %d\n", bestK);

fprintf("Validation Accuracy LDA : %.2f%%\n", ...
    bestValAccLDA*100);

fprintf("Validation Accuracy KNN : %.2f%%\n", ...
    bestValAccKNN*100);

fprintf("Test Accuracy LDA : %.2f%%\n", ...
    accuracy_LDA*100);

fprintf("Test Accuracy KNN : %.2f%%\n", ...
    accuracy_KNN*100);
