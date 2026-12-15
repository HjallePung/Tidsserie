clear;
close all;

if isfile("projectData26.mat")
    load("projectData26.mat");
else
    load("Project\projectData26.mat");
end

%% ========================================================================
%  MEGA SCRIPT
%    1. Data, effective precipitation and the joint Box-Jenkins model
%       (the earlier pipeline, used as the baseline and as the start values)
%    2. Kalman filter for the temperature (adaptive ARMA)
%    3. Kalman filter for the effective precipitation (adaptive ARMA)
%    4. Kalman filter for the waterflow, using the k-step input
%       predictions from steps 2 and 3
%    5. Comparison with the BJ baseline and plots
%  ========================================================================

%% Prepare data

y_full    = waterflowData(:);
temp_full = tempData(:);
nbd_full  = nbdData(:);

nbd_full(nbd_full == -1) = 0;

L = length(y_full);
N = floor(0.8*L);

idx_mod = (1:N)';
idx_val = (N+1:L)';

horizons = [1 15 30];
kMax = max(horizons);
nH   = numel(horizons);

%% Effective precipitation (rain + snowmelt)

alpha = 2.4;

snow = zeros(size(nbd_full));
melt = zeros(size(nbd_full));

rain = nbd_full.*(temp_full >= 0);

W = 0;

for t = 1:length(nbd_full)

    snowfall = nbd_full(t)*(temp_full(t) < 0);

    availableSnow = W + snowfall;

    melt(t) = min(availableSnow, alpha*max(temp_full(t),0));

    W = availableSnow - melt(t);

    snow(t) = W;

end

precip_full = rain + melt;

X_full = [temp_full precip_full];

z_multi      = iddata(y_full(idx_mod), X_full(idx_mod,:), 1);
z_multi_full = iddata(y_full, X_full, 1);

%% Structure choices (r, s, d) and starting guesses
% d  = pure delay, nb = number of free B coefficients (s+1),
% nf = number of free F coefficients (r). b0/f0 are only starting values.

cfg.T.d  = 38;
cfg.T.b0 = [0];            % length nb
cfg.T.f0 = [0 0];          % length nf

cfg.P.d  = 2;
cfg.P.b0 = [0 0];          % length nb
cfg.P.f0 = [0];            % length nf

cfg.N.C0 = [1 0 0 0];
cfg.N.D0 = [1 0 0];
cfg.N.Cfree = [false true false true];
cfg.N.Dfree = [false true true];

maxLagCCF = 100;
burn      = 365 + 50;           % seasonal differencing + filter transients
idxFit    = (burn+1:N)';        % samples used in the staged fits

%% Load previously estimated input (prewhitening) models

M_temp_input = load("tempModel.mat");

if isfield(M_temp_input,'mdl')
    M_temp_input = M_temp_input.mdl;
end

AT = M_temp_input.A;    CT = M_temp_input.C;
AP = [1 -1.148 0.1484];  CP = [1 -0.9584 zeros(1, 10) -0.0294];

% Prewhitened inputs (innovations)
eT = filter(AT,CT,temp_full);
eP = filter(AP,CP,precip_full);

%% ========================================================================
%  1a. STAGE 1: temperature  ->  waterflow  (B_T, F_T)
%  ========================================================================

yf_T = filter(AT,CT,y_full);          % waterflow filtered by temp prewhitener

figure('Name','Choice of r,s,d');
tl = tiledlayout(2,2);
title(tl,'Cross-correlation: prewhitened input vs. filtered output');

nexttile(1);
plotCCF(eT(idxFit), yf_T(idxFit), maxLagCCF, cfg.T.d, ...
    'Temp: prewhitened temp vs. filtered waterflow');

MT0 = idpoly(1, [zeros(1,cfg.T.d) cfg.T.b0], 1, 1, [1 cfg.T.f0]);
MT0.Structure.B.Free = [false(1,cfg.T.d) true(1,numel(cfg.T.b0))];
MT0.Structure.F.Free = [false true(1,numel(cfg.T.f0))];

opt_stage = polyestOptions;
opt_stage.Display = 'off';
opt_stage.EnforceStability = true;
opt_stage.SearchOptions.MaxIterations = 100;

zT = iddata(yf_T(idxFit), eT(idxFit), 1);
MT = pem(zT, MT0, opt_stage);

disp('Stage 1 (temperature):'); present(MT);

resT_f = yf_T - filter(MT.B, MT.F, eT);

nexttile(2);
plotCCF(eT(idxFit), resT_f(idxFit), maxLagCCF, [], ...
    'Temp: leftover after stage 1');

%% ========================================================================
%  1b. STAGE 2: effective precipitation -> residual of stage 1  (B_P, F_P)
%  ========================================================================

r1 = y_full - filter(MT.B, MT.F, temp_full);
r1 = r1 - mean(r1(idxFit));

rf_P = filter(AP,CP,r1);

nexttile(3);
plotCCF(eP(idxFit), rf_P(idxFit), maxLagCCF, cfg.P.d, ...
    'Precip: prewhitened precip vs. filtered residual');

MP0 = idpoly(1, [zeros(1,cfg.P.d) cfg.P.b0], 1, 1, [1 cfg.P.f0]);
MP0.Structure.B.Free = [false(1,cfg.P.d) true(1,numel(cfg.P.b0))];
MP0.Structure.F.Free = [false true(1,numel(cfg.P.f0))];

zP = iddata(rf_P(idxFit), eP(idxFit), 1);
MP = pem(zP, MP0, opt_stage);

disp('Stage 2 (effective precipitation):'); present(MP);

resP_f = rf_P - filter(MP.B, MP.F, eP);

nexttile(4);
plotCCF(eP(idxFit), resP_f(idxFit), maxLagCCF, [], ...
    'Precip: leftover after stage 2');

%% ========================================================================
%  1c. STAGE 3: noise model (C, D) on what neither input explains
%  ========================================================================

r2 = r1 - filter(MP.B, MP.F, precip_full);

aaACFPACFN(r2(idxFit), 60, "Residual after both inputs", 0.05);

MN0 = idpoly(cfg.N.D0, [], cfg.N.C0);
MN0.Structure.A.Free = cfg.N.Dfree;
MN0.Structure.C.Free = cfg.N.Cfree;

zN = iddata(r2(idxFit), [], 1);
MN = pem(zN, MN0, opt_stage);

disp('Stage 3 (noise, A = D):'); present(MN);

%% ========================================================================
%  1d. JOINT PEM: start from the three stage estimates
%  ========================================================================

BT = MT.B;  FT = MT.F;
BP = MP.B;  FP = MP.F;
Cn = MN.C;  Dn = MN.A;                % ARMA A(q) becomes D(q) in the BJ model

Mi = idpoly(1,{BT,BP},Cn,Dn,{FT,FP},MN.NoiseVariance,1);

Mi.Structure.B(1,1).Free = [false(1,cfg.T.d) true(1,numel(cfg.T.b0))];
Mi.Structure.F(1,1).Free = [false true(1,numel(cfg.T.f0))];

Mi.Structure.B(1,2).Free = [false(1,cfg.P.d) true(1,numel(cfg.P.b0))];
Mi.Structure.F(1,2).Free = [false true(1,numel(cfg.P.f0))];

Mi.Structure.C.Free = cfg.N.Cfree;
Mi.Structure.D.Free = cfg.N.Dfree;

opt_est = polyestOptions;
opt_est.Display = 'off';
opt_est.EnforceStability = true;
opt_est.SearchOptions.MaxIterations = 100;

M_BJ_final = pem(z_multi, Mi, opt_est);

present(M_BJ_final);

nExpected = numel(cfg.T.b0) + numel(cfg.T.f0) + ...
            numel(cfg.P.b0) + numel(cfg.P.f0) + ...
            sum(cfg.N.Cfree) + sum(cfg.N.Dfree);

assert(numel(getpvec(M_BJ_final,'free')) == nExpected, ...
    'Unexpected number of free parameters.');

%% ========================================================================
%  1e. BASELINE: BJ k-step predictions with FIXED-ARMA input forecasts
%  ========================================================================

hT = impz(CT,AT,kMax);
hP = impz(CP,AP,kMax);

T_pred = zeros(L,kMax);
P_pred = zeros(L,kMax);

for k = 1:kMax
    T_pred(:,k) = temp_full - filter(hT(1:k),1,eT);
    P_pred(:,k) = max(0,precip_full - filter(hP(1:k),1,eP));
end

evalIdx  = idx_val(idx_val >= N+60);
y_actual = y_full(evalIdx);

gT = impz(M_BJ_final.B{1}, M_BJ_final.F{1}, kMax);
gP = impz(M_BJ_final.B{2}, M_BJ_final.F{2}, kMax);

opt_pred = predictOptions('InitialCondition','z');

RMSE_BJ    = zeros(nH,1);
RMSE_naive = zeros(nH,1);
Pred_BJ    = cell(nH,1);

for i = 1:nH

    k = horizons(i);

    pred = predict(M_BJ_final, z_multi_full, k, opt_pred);
    yhat = pred.OutputData(evalIdx);

    for j = 0:k-1
        idx  = evalIdx-j;
        lead = k-j;
        dT = T_pred(idx,lead) - temp_full(idx);
        dP = P_pred(idx,lead) - precip_full(idx);
        yhat = yhat + gT(j+1)*dT + gP(j+1)*dP;
    end

    yhat = max(yhat,0);

    Pred_BJ{i}    = yhat;
    RMSE_BJ(i)    = sqrt(mean((y_actual - yhat).^2));
    RMSE_naive(i) = sqrt(mean((y_actual - y_full(evalIdx-k)).^2));
end

%% ========================================================================
%  2. + 3. KALMAN FILTERS FOR THE INPUTS (temperature and precipitation)
%
%  Each input is an ARMA model  A(q) x_t = C(q) e_t  whose coefficients at
%  the chosen lags are estimated recursively by a Kalman filter (random-walk
%  parameters); all other coefficients stay at the values of the existing
%  ARMA model. With these time-varying parameters the k-step prediction of
%  the input is computed by running the ARMA recursion k steps ahead.
%  ========================================================================

% --- settings: which coefficients may drift and how fast ------------------
kfT.lagsA = 1:min(2, numel(AT)-1);       % A coefficients at these lags are estimated
kfT.lagsC = 1:min(2, numel(CT)-1);       % C coefficients at these lags are estimated
kfT.Re    = 1e-8;                        % system noise (parameter drift), Re = kfT.Re*I
kfT.P0    = 1e-1;                        % initial parameter covariance
kfT.Rw    = var(eT(idxFit));             % measurement noise = innovation variance

kfP.lagsA = [1 2];
kfP.lagsC = [1 12];
kfP.Re    = 1e-9;
kfP.P0    = 1e-8;
kfP.Rw    = var(eP(idxFit));

KT = kalmanARMA(temp_full,   AT, CT, kfT.lagsA, kfT.lagsC, kfT.Rw, kfT.P0, kfT.Re, kMax);
KP = kalmanARMA(precip_full, AP, CP, kfP.lagsA, kfP.lagsC, kfP.Rw, kfP.P0, kfP.Re, kMax);

assert(KT.t0 <= burn && KP.t0 <= burn, ...
    'ARMA order is longer than the burn-in; increase burn.');

% Align as T_pred(s,k): the k-step prediction of the input at time s,
% made at time s-k (same layout as T_pred / P_pred above)
T_predKF = nan(L,kMax);
P_predKF = nan(L,kMax);

for k = 1:kMax
    tmp = KT.Xhat(1:L-k,k);
    T_predKF(k+1:L,k) = tmp;

    tmp = KP.Xhat(1:L-k,k);
    tmp(tmp < 0) = 0;                    % physical constraint (NaN stays NaN)
    P_predKF(k+1:L,k) = tmp;
end

% Input prediction errors on the validation data
errT_fix = zeros(nH,1);  errT_kf = zeros(nH,1);
errP_fix = zeros(nH,1);  errP_kf = zeros(nH,1);

for i = 1:nH
    k = horizons(i);
    errT_fix(i) = sqrt(mean((temp_full(evalIdx)   - T_pred(evalIdx,k)).^2));
    errT_kf(i)  = sqrt(mean((temp_full(evalIdx)   - T_predKF(evalIdx,k)).^2));
    errP_fix(i) = sqrt(mean((precip_full(evalIdx) - P_pred(evalIdx,k)).^2));
    errP_kf(i)  = sqrt(mean((precip_full(evalIdx) - P_predKF(evalIdx,k)).^2));
end

T_inputErr = table(horizons(:), errT_fix, errT_kf, errP_fix, errP_kf, ...
    'VariableNames',{'Horizon','Temp_fixedARMA','Temp_Kalman', ...
                     'Precip_fixedARMA','Precip_Kalman'});
disp('Input prediction RMSE (validation):');
disp(T_inputErr);

%% ========================================================================
%  4. KALMAN FILTER FOR THE WATERFLOW
%
%  y_t = gT_t*uT_t + gP_t*uP_t + v_t,      D(q) v_t = C(q) e_t
%      uT = B_T/F_T * temp,   uP = B_P/F_P * precip     (fixed filters)
%      D = 1 + d1 q^-1 + d2 q^-2,   C = 1 + c1 q^-1 + c3 q^-3
%
%  One-step predictor, linear in the parameters:
%      y_t = gT*(uT_t + d1*uT_{t-1} + d2*uT_{t-2})
%          + gP*(uP_t + d1*uP_{t-1} + d2*uP_{t-2})
%          - d1*y_{t-1} - d2*y_{t-2} + c1*e_{t-1} + c3*e_{t-3} + e_t
%
%  State (random walk):  x = [gT gP d1 d2 c1 c3]'
%  The k-step predictions use the input predictions from the Kalman
%  filters above (and, for comparison, from the fixed ARMA models).
%  ========================================================================

uT = filter(M_BJ_final.B{1}, M_BJ_final.F{1}, temp_full);
uP = filter(M_BJ_final.B{2}, M_BJ_final.F{2}, precip_full);

Cbj = M_BJ_final.C;
Dbj = M_BJ_final.D;
x0  = [1; 1; Dbj(2); Dbj(3); Cbj(2); Cbj(4)];
nPar = numel(x0);

% --- tuning knobs ---------------------------------------------------------
Rw_wf = M_BJ_final.NoiseVariance;        % measurement noise
P0_wf = 1*eye(nPar);                     % initial parameter covariance
%                  gT   gP   d1   d2   c1   c3
Re_wf = diag([    1e-6 1e-6 1e-7 1e-7 1e-7 0]);   % how fast each parameter may drift

% --- Kalman filter --------------------------------------------------------
Akf   = eye(nPar);
Rx_t1 = P0_wf;
xw    = repmat(x0,1,L);                  % estimated states x_{t|t}
hw    = zeros(L,1);                      % one-step prediction error
yhat1 = zeros(L,1);
xwStd = zeros(nPar,L);
ywStd = zeros(L,1);

for t = 4:L

    x_t1 = Akf*xw(:,t-1);
    d1   = x_t1(3);
    d2   = x_t1(4);

    Hreg = [ uT(t) + d1*uT(t-1) + d2*uT(t-2), ...
             uP(t) + d1*uP(t-1) + d2*uP(t-2), ...
             -y_full(t-1), -y_full(t-2), ...
             hw(t-1), hw(t-3) ];

    Ry       = Hreg*Rx_t1*Hreg' + Rw_wf;
    Kt       = Rx_t1*Hreg'/Ry;
    yhat1(t) = Hreg*x_t1;
    hw(t)    = y_full(t) - yhat1(t);
    xw(:,t)  = x_t1 + Kt*hw(t);

    % (Optional) keep D(q) stable
    % if abs(xw(4,t)) >= 0.99 || abs(xw(3,t)) >= 1 + xw(4,t) - 0.01
    %     xw(3:4,t) = x_t1(3:4);
    % end

    Rx_t  = Rx_t1 - Kt*Ry*Kt';
    Rx_t1 = Akf*Rx_t*Akf' + Re_wf;

    xwStd(:,t) = sqrt(diag(Rx_t));
    ywStd(t)   = sqrt(Ry);
end

% Noise part with the filtered gains
vw = y_full - xw(1,:)'.*uT - xw(2,:)'.*uP;

% --- k-step predictions, parameters frozen at time t = s-k ----------------
% variant 1: input forecasts from the fixed ARMA models
% variant 2: input forecasts from the Kalman filters (steps 2 and 3)
Tsets = {T_pred, T_predKF};
Psets = {P_pred, P_predKF};
variantNames = {'KF waterflow, fixed-ARMA inputs','KF waterflow, Kalman inputs'};

RMSE_wf = zeros(nH,2);
Pred_wf = cell(nH,2);

for v = 1:2
    for i = 1:nH

        k    = horizons(i);
        sIdx = (k+1:L)';

        % k-step estimate of the input parts
        cT = uT;
        cP = uP;
        for j = 0:k-1
            idx  = sIdx - j;
            lead = k - j;
            cT(sIdx) = cT(sIdx) + gT(j+1)*(Tsets{v}(idx,lead) - temp_full(idx));
            cP(sIdx) = cP(sIdx) + gP(j+1)*(Psets{v}(idx,lead) - precip_full(idx));
        end

        s  = (burn+k+1:L)';              % target times
        tt = s - k;                      % time the prediction is made

        gTt = xw(1,tt)';  gPt = xw(2,tt)';
        d1  = xw(3,tt)';  d2  = xw(4,tt)';
        c1  = xw(5,tt)';  c3  = xw(6,tt)';

        % Past prediction errors known at time t; future ones are 0
        eh = zeros(numel(tt),k+3);       % eh(:,3+j) = e(t+j)
        eh(:,1) = hw(tt-2);
        eh(:,2) = hw(tt-1);
        eh(:,3) = hw(tt);

        % ARMA noise model run k steps ahead
        vh = zeros(numel(tt),k+2);       % vh(:,2+j) = v(t+j)
        vh(:,1) = vw(tt-1);
        vh(:,2) = vw(tt);
        for j = 1:k
            vh(:,2+j) = -d1.*vh(:,2+j-1) - d2.*vh(:,2+j-2) ...
                        + c1.*eh(:,3+j-1) + c3.*eh(:,3+j-3);
        end

        yk = gTt.*cT(s) + gPt.*cP(s) + vh(:,2+k);
        yk = max(yk,0);

        isVal = (s >= N+60);             % same samples as evalIdx

        RMSE_wf(i,v) = sqrt(mean((y_full(s(isVal)) - yk(isVal)).^2));
        Pred_wf{i,v} = yk(isVal);
    end
end

%% ========================================================================
%  5. RESULTS
%  ========================================================================

T_cmp = table(horizons(:), RMSE_naive, RMSE_BJ, RMSE_wf(:,1), RMSE_wf(:,2), ...
    100*(1-RMSE_wf(:,1)./RMSE_BJ), 100*(1-RMSE_wf(:,2)./RMSE_BJ), ...
    'VariableNames',{'Horizon','RMSE_Naive','RMSE_BJ', ...
                     'RMSE_KF_fixedIn','RMSE_KF_KFin', ...
                     'KFfixedIn_vs_BJ_pct','KFKFin_vs_BJ_pct'});
disp('Waterflow k-step RMSE (validation):');
disp(T_cmp);

checkIfWhite(hw(evalIdx),50);

%% Plots

tPlot = (burn+1:L)';

% ---- Input Kalman filters: parameter trajectories -----------------------
plotKFparams(KT, kfT, tPlot, N, 'Temperature ARMA: Kalman parameter estimates');
plotKFparams(KP, kfP, tPlot, N, 'Effective precipitation ARMA: Kalman parameter estimates');

% ---- Input predictions on the validation data ---------------------------
figure('Name','Input predictions');
tl = tiledlayout(2,nH,'TileSpacing','compact');
title(tl,'k-step input predictions (validation): measured, fixed ARMA, Kalman');
for i = 1:nH
    k = horizons(i);
    nexttile(i);
    plot(evalIdx, temp_full(evalIdx), 'k'); hold on;
    plot(evalIdx, T_pred(evalIdx,k),   'b');
    plot(evalIdx, T_predKF(evalIdx,k), 'r');
    title(sprintf('Temperature, %d-step',k)); grid on;
    if i == 1, ylabel('Temperature'); legend('Measured','Fixed ARMA','Kalman','Location','best'); end

    nexttile(nH+i);
    plot(evalIdx, precip_full(evalIdx), 'k'); hold on;
    plot(evalIdx, P_pred(evalIdx,k),    'b');
    plot(evalIdx, P_predKF(evalIdx,k),  'r');
    title(sprintf('Eff. precipitation, %d-step',k)); grid on; xlabel('Day');
    if i == 1, ylabel('Effective precipitation'); end
end

% ---- Waterflow Kalman parameters -----------------------------------------
names = {'g_T (temp gain)','g_P (precip gain)','d_1','d_2','c_1','c_3'};

figure('Name','Waterflow Kalman parameters');
tl = tiledlayout(3,2,'TileSpacing','compact');
title(tl,'Waterflow: estimated parameters (blue, +/- 1 std dotted), BJ start value (red)');
for p = 1:nPar
    nexttile;
    plot(tPlot, xw(p,tPlot)', 'b', 'LineWidth',1.1); hold on;
    plot(tPlot, xw(p,tPlot)' + xwStd(p,tPlot)', 'b:');
    plot(tPlot, xw(p,tPlot)' - xwStd(p,tPlot)', 'b:');
    yline(x0(p), 'r--');
    xline(N+1, 'g--');
    title(names{p}); grid on;
end

% ---- Waterflow one-step error --------------------------------------------
figure('Name','Waterflow one-step error');
plot(tPlot, hw(tPlot), 'b'); hold on;
plot(tPlot,  1.96*ywStd(tPlot), 'r--');
plot(tPlot, -1.96*ywStd(tPlot), 'r--');
xline(N+1, 'g--', 'Validation start');
title('Waterflow Kalman one-step prediction error'); xlabel('Time [days]'); grid on;

% ---- Waterflow predictions per horizon -----------------------------------
for i = 1:nH
    figure;
    plot(y_actual, 'k', 'LineWidth',1.5); hold on;
    plot(Pred_BJ{i},      'b',  'LineWidth',1.0);
    plot(Pred_wf{i,1},    'm',  'LineWidth',1.0);
    plot(Pred_wf{i,2},    'r',  'LineWidth',1.1);
    legend('Measured','BJ (fixed ARMA inputs)',variantNames{1},variantNames{2}, ...
        'Location','best');
    title(sprintf('%d-step waterflow prediction',horizons(i)));
    xlabel('Validation time [days]'); ylabel('Waterflow [m^3/s]'); grid on;
end

% ---- RMSE overview --------------------------------------------------------
figure('Name','RMSE overview');
bar(categorical(compose('%d-step',horizons(:)), compose('%d-step',horizons(:))), ...
    [RMSE_naive RMSE_BJ RMSE_wf(:,1) RMSE_wf(:,2)], 'grouped');
legend('Naive','BJ',variantNames{1},variantNames{2},'Location','best');
ylabel('RMSE'); grid on; title('Waterflow prediction RMSE (validation)');

%% Save

save("MegaKF_results.mat","KT","KP","xw","xwStd","hw","T_cmp","T_inputErr", ...
     "M_BJ_final","x0","kfT","kfP","Re_wf");

%% ========================================================================
%  Local functions
%  ========================================================================

function plotCCF(u, y, maxLag, lagMark, ttl)
% Sample cross-correlation corr(u(t), y(t+k)), k = 0..maxLag, with 95% bounds.
% lagMark: chosen delay d (green line); pass [] for none.

    u = u(:) - mean(u);
    y = y(:) - mean(y);
    n = numel(u);

    r = zeros(maxLag+1,1);
    for k = 0:maxLag
        r(k+1) = sum(u(1:n-k).*y(1+k:n)) / (n*std(u,1)*std(y,1));
    end

    stem(0:maxLag, r, 'filled', 'MarkerSize', 3);
    hold on;
    yline( 1.96/sqrt(n), 'r--');
    yline(-1.96/sqrt(n), 'r--');
    yline(0, 'k-');

    if ~isempty(lagMark)
        xline(lagMark, 'g-', sprintf('d = %d', lagMark), ...
            'LabelVerticalAlignment', 'bottom');
    end

    title(ttl);
    xlabel('Lag k');
    ylabel('Correlation');
    grid on;
    hold off;
end


function out = kalmanARMA(xs, A0, C0, lagsA, lagsC, Rw, P0, Re, kMax)
% Kalman filter for an ARMA model  A(q) x_t = C(q) e_t  with random-walk
% parameters. Only the coefficients at lagsA (in A) and lagsC (in C) are
% estimated; the others are fixed at the values in A0 and C0.
%
%   x_t = -sum_i a_i x_{t-i} + sum_j c_j e_{t-j} + e_t
%       = offset_t (fixed coefficients) + Hreg_t * theta + e_t
%   theta = [a_i (i in lagsA); c_j (j in lagsC)],   Hreg = [-x_{t-lagsA}, e_{t-lagsC}]
%
% The unknown e_t are replaced by the one-step prediction errors h_t.
%
% Output (struct):
%   xt    estimated parameters x_{t|t}               (nPar x L)
%   h     one-step prediction error                  (L x 1)
%   xStd  one std of each parameter                  (nPar x L)
%   yStd  one std of the one-step prediction         (L x 1)
%   Xhat  Xhat(t,j) = prediction of x_{t+j} made at time t with the
%         parameters at time t (NaN before the filter has started)   (L x kMax)
%   t0    first sample the filter is run on

    xs = xs(:);
    L  = numel(xs);
    A0 = A0(:)';
    C0 = C0(:)';
    lagsA = lagsA(:)';
    lagsC = lagsC(:)';

    na = numel(A0) - 1;
    nc = numel(C0) - 1;
    nA = numel(lagsA);
    nC = numel(lagsC);
    nPar = nA + nC;

    Afix = A0;  Afix(lagsA+1) = 0;       % fixed part of the polynomials
    Cfix = C0;  Cfix(lagsC+1) = 0;

    theta0 = [A0(lagsA+1) C0(lagsC+1)]';

    t0 = max(na,nc) + 1;

    Akf   = eye(nPar);                   % random-walk parameters
    Re    = Re*eye(nPar);
    Rx_t1 = P0*eye(nPar);

    xt   = repmat(theta0,1,L);
    h    = zeros(L,1);
    xStd = zeros(nPar,L);
    yStd = zeros(L,1);

    for t = t0:L

        x_t1 = Akf*xt(:,t-1);

        % Contribution of the fixed coefficients
        offset = -Afix(2:end)*xs(t-1:-1:t-na) + Cfix(2:end)*h(t-1:-1:t-nc);

        % Regressor for the estimated coefficients
        Hreg = [ -xs(t-lagsA)' , h(t-lagsC)' ];

        Ry   = Hreg*Rx_t1*Hreg' + Rw;
        Kt   = Rx_t1*Hreg'/Ry;
        yhat = offset + Hreg*x_t1;
        h(t) = xs(t) - yhat;
        xt(:,t) = x_t1 + Kt*h(t);

        Rx_t  = Rx_t1 - Kt*Ry*Kt';
        Rx_t1 = Akf*Rx_t*Akf' + Re;

        xStd(:,t) = sqrt(diag(Rx_t));
        yStd(t)   = sqrt(Ry);
    end

    % k-step predictions from every time t, parameters frozen at time t,
    % future prediction errors set to zero
    Xhat = nan(L,kMax);

    for t = t0:L

        Acur = Afix;  Acur(lagsA+1) = xt(1:nA,t)';
        Ccur = Cfix;  Ccur(lagsC+1) = xt(nA+1:end,t)';

        buf  = [xs(t-na+1:t); zeros(kMax,1)];    % buf(na+j)  = x(t+j)
        ebuf = [h(t-nc+1:t);  zeros(kMax,1)];    % ebuf(nc+j) = e(t+j)

        for j = 1:kMax
            pastX = buf(na+j-1:-1:j);
            pastE = ebuf(nc+j-1:-1:j);
            buf(na+j) = -Acur(2:end)*pastX + Ccur(2:end)*pastE;
        end

        Xhat(t,:) = buf(na+1:end)';
    end

    out = struct('xt',xt,'h',h,'xStd',xStd,'yStd',yStd,'Xhat',Xhat,'t0',t0, ...
                 'theta0',theta0);
end


function plotKFparams(K, kf, tPlot, N, ttl)
% Parameter trajectories (+/- 1 std) for one input Kalman filter.

    nPar = size(K.xt,1);
    names = [compose('a_%d',kf.lagsA(:)); compose('c_%d',kf.lagsC(:))];

    figure('Name',ttl);
    nc = 2;
    nr = ceil(nPar/nc);
    tl = tiledlayout(nr,nc,'TileSpacing','compact');
    title(tl, ttl);

    for p = 1:nPar
        nexttile;
        plot(tPlot, K.xt(p,tPlot)', 'b', 'LineWidth',1.1); hold on;
        plot(tPlot, K.xt(p,tPlot)' + K.xStd(p,tPlot)', 'b:');
        plot(tPlot, K.xt(p,tPlot)' - K.xStd(p,tPlot)', 'b:');
        yline(K.theta0(p), 'r--');
        xline(N+1, 'g--');
        title(names{p}); grid on;
    end
end