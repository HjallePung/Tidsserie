clear;
close all;
clc;

%% Load data

y = load("CourseMaterial\Code\data\tar2.dat");
y = y(:);
N = length(y);

%% Define state-space equations

A = eye(2);

Re = [0.004 0;
      0     0];

Rw = 1.25;

%% Initial values

Rx_t1 = 10*eye(2);

h_et  = zeros(N,1);
xt    = zeros(2,N);
yhat1 = nan(N,1);
yhat2 = nan(N,1);

%% Kalman filter

for t = 3:N

    % Predict the state
    x_t1 = A*xt(:,t-1);
    Ct = [-y(t-1), -y(t-2)];

    % Calculate prediction error variance and Kalman gain
    Ry = Ct*Rx_t1*Ct' + Rw;
    Kt = Rx_t1*Ct'/Ry;

    % Calculate prediction residual
    yhat = Ct*x_t1;
    h_et(t) = y(t) - yhat;

    % Update parameter estimates
    xt(:,t) = x_t1 + Kt*h_et(t);

    % Update covariance matrices
    Rx_t  = Rx_t1 - Kt*Ry*Kt';
    Rx_t1 = A*Rx_t*A' + Re;

    % Form one-step prediction
    if t+1 <= N
        Ct1 = [-y(t), -y(t-1)];
        yhat1(t+1) = Ct1*xt(:,t);
    end

    % Form two-step prediction
    if t+2 <= N
        Ct2 = [-yhat1(t+1), -y(t)];
        yhat2(t+2) = Ct2*xt(:,t);
    end

end

%% Plot data and estimated parameters

figure('Position',[100 100 1000 700])

subplot(3,1,1)
plot(y)
title('AR(2) process')
ylabel('y_t')
grid on

subplot(3,1,2)
plot(xt(1,:))
title('Estimated parameter a_1')
ylabel('a_1')
grid on

subplot(3,1,3)
plot(xt(2,:))
title('Estimated parameter a_2')
ylabel('a_2')
xlabel('Time')
grid on

%% Plot predictions

indV = N-99:N;

figure('Position',[100 100 1000 500])
plot(indV,[y(indV), yhat1(indV), yhat2(indV)])
legend('Actual data','1-step prediction','2-step prediction')
title('Data vs predictions')
xlabel('Time')
xlim([indV(1), indV(end)])
grid on

%% Prediction residuals

error1 = y(indV) - yhat1(indV);
error2 = y(indV) - yhat2(indV);

%% Evaluate performance

fprintf('Final estimate of a1: %.6f\n',xt(1,end));
fprintf('Final estimate of a2: %.6f\n',xt(2,end));

fprintf('\nTotal SSE: %.6f\n',sum(h_et(3:end).^2));

fprintf('\nLast 100 samples:\n');
fprintf('1-step SSE: %.6f\n',sum(error1.^2));
fprintf('2-step SSE: %.6f\n',sum(error2.^2));

fprintf('1-step residual variance: %.6f\n',var(error1));
fprintf('2-step residual variance: %.6f\n',var(error2));

%% Residual analysis
aaACFPACFN(h_et(3:end),40,"Kalman residuals",0.05);