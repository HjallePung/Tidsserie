%% Initialize Data
clc;
clear all;
close all;
load("projectData26.mat");


lags = 40;
trainingEnd = floor(length(waterflowData)*0.8); 

period = 365; %Guess from data


bcNormPlot(waterflowData,true)



%%
plot(log(waterflowData));
waterLog = (log(waterflowData));



%%  Plot data
mlzm = mean(waterLog);
waterLogZM = waterLog - mlzm;

aaACFPACFN(waterLogZM, 400, "waterflow", 0.05);





%% Apply period to the data
A365 = [1 zeros(1,365) -0.1];
A1 = [1 -1];
WFTDNoSeason = filter(A365, 1, waterLogZM);
WFTDNoSeason = filter(A1, 1, WFTDNoSeason);
WFTDNoSeason = WFTDNoSeason(400:end);

figure;
plot(WFTDNoSeason)
figure;
aaACFPACFN(WFTDNoSeason, 40, "season removed",0.05);




%% Create Model
modelinit = idpoly([1 0 1 0 1 1 0 1 0 0 0 0 1], [], [1 0 0 0 0 0 0 0 1 ]);
modelinit.Structure.a.Free = modelinit.a;
modelinit.Structure.c.Free = modelinit.c;

mod1 = pem(WFTDNoSeason, modelinit);

present(mod1)

e_hat = aaFilter(mod1.a,mod1.c,WFTDNoSeason,lags);

aaACFPACFN(e_hat, lags, "residual", 0.05);

figure
plot(e_hat)

mod1.a = conv(A365, mod1.a);
mod1.a = conv(A1,mod1.a);

%% Model Step
modelinit = idpoly([1 1 ], [], [1 0 1 0 0 1]);
modelinit.Structure.c.Free = modelinit.c;
modelinit.Structure.a.Free = modelinit.a;
mod2 = pem(waterLogZM, modelinit);

present(mod2)

e_hat = aaFilt(mod2.a,mod2.c,waterLogZM);

aaACFPACFN(e_hat, 40, "residual", 0.05);

figure
plot(e_hat)

%Add back the season
%mod2.a = conv(mod2.a, A365);

Save model
save("myData.mat");


Load model
clear all;
load("myData.mat");


%%  Create the predictors for k = 1,15, 30
k = [1 15 30];

mod = mod1;

y_hat_1 = aaPredict(waterLogZM, mod.c,mod.a,k(1));
y_hat_1 = exp(y_hat_1 + mlzm);
y_hat_15 = aaPredict(waterLogZM, mod.c,mod.a,k(2));
y_hat_15 = exp(y_hat_15 + mlzm);
y_hat_30 = aaPredict(waterLogZM, mod.c,mod.a,k(3));
y_hat_30 = exp(y_hat_30 + mlzm);

%% Plot the output prediction and compare to the validation data.

pstart = 1600;
kMax = 400;

f1 = figure;
indV = pstart:pstart+kMax-1;
plot([waterflowData(1:pstart+kMax-1)])
xlim([pstart-30 pstart+kMax])
hold on
plot(indV, y_hat_1(indV))
hold on
plot(indV, y_hat_15(indV))
hold on
plot(indV, y_hat_30(indV))
indV = pstart-1:pstart+kMax-1;
% plot( indV, pred_yk(indV) + 2*sqrt(var_yk(indV)),'b:' )
% plot( indV, pred_yk(indV) - 2*sqrt(var_yk(indV)),'b:' )
figProp = get(f1);
line( [pstart pstart], figProp.CurrentAxes.YLim, 'Color', 'red', 'LineStyle', ':' )
hold off
legend('Output data', 'k = 1', 'k = 15', 'k = 30', 'Prediction starts','Location','NW')
xlabel('Time')
title( 'Predicting the output for k=1')

%% Calculating Residuals

resid_1 = waterflowData(indV) - y_hat_1(indV);
resid_15 = waterflowData(indV) - y_hat_15(indV);
resid_30 = waterflowData(indV) - y_hat_30(indV);

variance_1 = var(resid_1);
variance_15 = var(resid_15);
variance_30 = var(resid_30);


%ACFPACFN for k = 1 directly after training data
aaACFPACFN(resid_1, 40, "resid1", 0.05);

%ACFPACFN for k = 15 directly after training data
aaACFPACFN(resid_15, 40, "resid15", 0.05);

%ACFPACFN for k = 30 directly after training data
aaACFPACFN(resid_30, 40, "resid30", 0.05);

%% Six months ahead

pstart = 1600 + 6*30;
kMax = 2*30;

f1 = figure;
indV = pstart:pstart+kMax-1;
plot([waterflowData(1:pstart+kMax-1)])
xlim([pstart-30 pstart+kMax])
hold on
plot(indV, y_hat_1(indV))
hold on
plot(indV, y_hat_15(indV))
hold on
plot(indV, y_hat_30(indV))
indV = pstart-1:pstart+kMax-1;
% plot( indV, pred_yk(indV) + 2*sqrt(var_yk(indV)),'b:' )
% plot( indV, pred_yk(indV) - 2*sqrt(var_yk(indV)),'b:' )
figProp = get(f1);
line( [pstart pstart], figProp.CurrentAxes.YLim, 'Color', 'red', 'LineStyle', ':' )
hold off
legend('Output data', 'k = 1', 'k = 15', 'k = 30', 'Prediction starts','Location','NW')
xlabel('Time')
title( 'Predicting the output for k=1')

%% Calculating Residuals

resid_6m_1 = waterflowData(indV) - y_hat_1(indV);
resid_6m_15 = waterflowData(indV) - y_hat_15(indV);
resid_6m_30 = waterflowData(indV) - y_hat_30(indV);

variance_6m_1 = var(resid_6m_1);
variance_6m_15 = var(resid_6m_15);
variance_6m_30 = var(resid_6m_30);

%ACFPACFN for k = 1 after six months
aaACFPACFN(resid_6m_1, 40, "resid1", 0.05);

%Whiteness test for k=1
checkIfWhite(resid_6m_1)

%ACFPACFN for k = 15 after six months
aaACFPACFN(resid_6m_15, 40, "resid15", 0.05);

%ACFPACFN for k = 30 after six months
aaACFPACFN(resid_6m_30, 40, "resid30", 0.05);

%Naive predictor
naive_1 = filter([zeros(1, 1) 1], 1, waterflowData);
naive_15 = filter([zeros(1, 15) 1], 1, waterflowData);
naive_30 = filter([zeros(1, 30) 1], 1, waterflowData);

resid_naive_1 = waterflowData(indV) - naive_1(indV);
resid_naive_15 = waterflowData(indV) - naive_15(indV);
resid_naive_30 = waterflowData(indV) - naive_30(indV);

variance_naive_1 = var(resid_naive_1);
variance_naive_15 = var(resid_naive_15);
variance_naive_30 = var(resid_naive_30);

figure;
plot(y_hat_30);
hold on;
plot(naive_30);
hold on;
plot(waterflowData)




%% Save data again
save('myData.mat');

%% Load data again
clear all;
load('myData.mat');

%% Compare residuals
disp(table( ...
    [1; 15; 30], ...
    [variance_1; variance_15; variance_30], ...
    [variance_6m_1; variance_6m_15; variance_6m_30], ...
    [variance_naive_1; variance_naive_15; variance_naive_30], ...
    compose('%+.2f%%', 100 * ( ...
        [variance_6m_1; variance_6m_15; variance_6m_30] ./ ...
        [variance_1; variance_15; variance_30] - 1)), ...
    'VariableNames', {'Prediction Horizon', ...
                      'Original Variance', ...
                      '6-Month Variance', ...
                      'Naive Variance', ...
                      'Relative Change'}));
